import sys
import os
code_path = 'your code path' # e.g. '/home/username/ProS'
sys.path.append(code_path)
sys.path.append(os.path.join(code_path, "src"))
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from clip import clip
from clip.model import CLIP,LoraCLIP, LayerNorm, CrossAttentionTransformer
import math
import torch.nn as nn
from PIL import Image
from functools import reduce
from operator import mul
from src.utils import utils
from clip.simple_tokenizer import SimpleTokenizer as _Tokenizer
try:
    from torchvision.transforms import InterpolationMode
    BICUBIC = InterpolationMode.BICUBIC
except ImportError:
    BICUBIC = Image.BICUBIC
_tokenizer = _Tokenizer()

class TextEncoder(nn.Module):
    def __init__(self, clip_model:CLIP):
        super().__init__()
        self.transformer = clip_model.transformer
        self.positional_embedding = clip_model.positional_embedding
        self.ln_final = clip_model.ln_final
        self.text_projection = clip_model.text_projection
        self.dtype = clip_model.dtype

    def forward(self, prompts, tokenized_prompts):
        x = prompts + self.positional_embedding.type(self.dtype) # 400, 77, 512
        x = x.permute(1, 0, 2)  # NLD -> LND
        x = self.transformer(x)
        x = x.permute(1, 0, 2)  # LND -> NLD
        x = self.ln_final(x).type(self.dtype)

        # x.shape = [batch_size, n_ctx, transformer.width]
        # take features from the eot embedding (eot_token is the highest number in each sequence)
        x = x[torch.arange(x.shape[0]), tokenized_prompts.argmax(dim=-1)] @ self.text_projection 

        return x


class TextPromptLearner(nn.Module):
    def __init__(self, cfg, classnames, clip_model:CLIP, device):
        super().__init__()
        n_cls = len(classnames) # 300
        n_ctx = cfg.tp_N_CTX  # number of context tokens
        dtype = clip_model.dtype # float32
        self.ctx_dim = clip_model.ln_final.weight.shape[0]
        clip_imsize = clip_model.visual.input_resolution # 224
        cfg_imsize = cfg.image_size
        assert cfg_imsize == clip_imsize, f"cfg_imsize ({cfg_imsize}) must equal to clip_imsize ({clip_imsize})"

        # random initialization
        # print("Initializing a generic context")
        ctx_vectors = torch.empty(n_ctx, self.ctx_dim, dtype=dtype).to(device)
        nn.init.normal_(ctx_vectors, std=0.02)

        self.ctx = nn.Parameter(ctx_vectors)  # to be optimized

        classnames = [name.replace("_", " ") for name in classnames]
        name_lens = [len(_tokenizer.encode(name)) for name in classnames] # 300
        # This is a photo of CLS from P domain.
        # an example of CLS from P domain.
        # a P photo of CLS.
        # P CLS
        # a photo of CLS from P domain.
        # prompts = ["a " + "X "*n_ctx +"photo of "+ name + '.' for name in classnames] # xxxxxxxxx classname .
        prompts = ["a photo of " + name + " from " + "X "*n_ctx +"domain." for name in classnames] # xxxxxxxxx classname .
        self.prefix_index = [length+5 for length in name_lens] # SOS a photo of classname from 
        print("Text Prompt Exampel:" + prompts[0])
        tokenized_prompts = torch.cat([clip.tokenize(p) for p in prompts]).to(device) # [300,77]
    
        with torch.no_grad():
            embedding = clip_model.token_embedding(tokenized_prompts).type(dtype) # 300, 77, 512
        self.n_cls = n_cls
        self.n_ctx = n_ctx

        self.register_buffer("origin_text_embedding",embedding)
       
        self.tokenized_prompts = tokenized_prompts  # torch.Tensor
    def forward(self):
        ctx = self.ctx
        if ctx.dim() == 2:
            ctx = ctx.unsqueeze(0).expand(self.n_cls, -1, -1)
      
        prompts = [torch.cat([self.origin_text_embedding[i,:self.prefix_index[i]],ctx[i],self.origin_text_embedding[i,self.prefix_index[i]+self.n_ctx:]],dim=0).view(1,-1,self.ctx_dim) for i in range(self.n_cls)]
        prompts = torch.cat(prompts, dim=0)
        
        return prompts # 300,77,512
    
class PromptLearner(nn.Module):
    def __init__(self, cfg, classnames, clip_model, device):
        super().__init__()
        n_cls = len(classnames)
        n_ctx = cfg.tp_N_CTX  # number of context tokens 4
        dtype = clip_model.dtype # float32
        ctx_dim = clip_model.ln_final.weight.shape[0]
        clip_imsize = clip_model.visual.input_resolution # 224
        cfg_imsize = cfg.image_size
        assert cfg_imsize == clip_imsize, f"cfg_imsize ({cfg_imsize}) must equal to clip_imsize ({clip_imsize})"

        # random initialization
        print("Initializing a generic context")
        ctx_vectors = torch.empty(n_ctx, ctx_dim, dtype=dtype).to(device) # 4, 512
        nn.init.normal_(ctx_vectors, std=0.02)
        prompt_prefix = " ".join(["X"] * n_ctx) # eg. X X X X X

        print(f'Initial context: "{prompt_prefix}"') # 'X X X X X X X X X X X X X X X X'
        print(f"Number of context words (tokens): {n_ctx}")

        self.ctx = nn.Parameter(ctx_vectors)  # to be optimized 4,512 

        classnames = [name.replace("_", " ") for name in classnames]
        name_lens = [len(_tokenizer.encode(name)) for name in classnames]
        prompts = [prompt_prefix + " " + name + "." for name in classnames] # xxxxxxxxx classname .

        tokenized_prompts = torch.cat([clip.tokenize(p) for p in prompts]).to(device)
        with torch.no_grad():
            embedding = clip_model.token_embedding(tokenized_prompts).type(dtype)

        # These token vectors will be saved when in save_model(),
        # but they should be ignored in load_model() as we want to use
        # those computed using the current class names
        self.register_buffer("token_prefix", embedding[:, :1, :])  # SOS
        self.register_buffer("token_suffix", embedding[:, 1 + n_ctx :, :])  # CLS, EOS

        self.n_cls = n_cls
        self.n_ctx = n_ctx
        self.tokenized_prompts = tokenized_prompts  # torch.Tensor
        self.name_lens = name_lens

    def forward(self):
        ctx = self.ctx
        if ctx.dim() == 2:
            ctx = ctx.unsqueeze(0).expand(self.n_cls, -1, -1) 

        prefix = self.token_prefix
        suffix = self.token_suffix

        
        prompts = torch.cat(
            [
                prefix,  # (n_cls, 1, dim)
                ctx,     # (n_cls, n_ctx, dim)
                suffix,  # (n_cls, *, dim)
            ],
            dim=1,
        )
        return prompts

class gapnet(nn.Module):
    def __init__(self, cfg, dict_clss: dict, dict_doms: dict, device):
        super().__init__()
        self.cfg = cfg
        self.device = device
        self.dict_clss = dict_clss

        self.dict_doms = dict_doms
        self.dom_num_tokens = len(self.dict_doms)
        # self.cls_num_tokens = len(self.dict_clss)
        self.attr_num_tokens = cfg.attr_num
        origin_clip = self.load_clip()
        clip: LoraCLIP = self.load_lora_clip()
        self.encode_image = origin_clip.encode_image
        self.conv1 = clip.visual.conv1  # Conv2d(3, 768, kernel_size=(32, 32), stride=(32, 32), bias=False)
        vision_width = self.conv1.out_channels  # 768
        self.feature_template = clip.visual.class_embedding
        self.feature_proj = clip.visual.proj
        patch_size = self.conv1.kernel_size
        self.clip_positional_embedding = clip.visual.positional_embedding
        self.text_embedding = clip.token_embedding
        self.text_position_embedding = clip.positional_embedding
        width = self.text_embedding.embedding_dim  # 512

        # Insert CrossAttentionTransformer between CLIP layers
        self.transformer = clip.visual.transformer
        self.generator = CrossAttentionTransformer(vision_width, self.cfg.generator_layer, self.cfg.generator_head,
                                                   width, width)
        self.gen_ln = LayerNorm(vision_width)

        self.ln_pre = clip.visual.ln_pre
        self.ln_post = clip.visual.ln_post

        # visual attribute token projection to text space
        self.attr_projector = nn.Linear(vision_width, width)

        if self.cfg.tp_N_CTX != -1:
            if self.cfg.use_NTP == 1:  # all text prompt tuning
                self.text_prompt_learner = PromptLearner(self.cfg, self.dict_clss.keys(), clip, device)
            else:
                self.text_prompt_learner = TextPromptLearner(self.cfg, self.dict_clss.keys(), clip, device)
            self.text_encoder = TextEncoder(clip)
            self.tokenized_prompts = self.text_prompt_learner.tokenized_prompts
        else:
            self.text_encoder = clip.encode_text

        # definition of attr prompts
        val = math.sqrt(6. / float(3 * reduce(mul, patch_size, 1) + vision_width))  # noqa
        self.attr_prompts = nn.Parameter(torch.zeros(self.attr_num_tokens, vision_width))  # num_token, prompt_dim
        nn.init.uniform_(self.attr_prompts.data, -val, val)

        # definition of retrieve file npy
        self.attribute_npy_bank = torch.Tensor(np.load(self.cfg.attribute_npy_bank)).to(
            self.device)  # all_attr_num, 512

    def incorporate_prompt(self, x, dom_index, stage):
        # combine prompt embeddings with image-patch embeddings
        B = x.shape[0]  # batch size

        if stage in [1, 2]:
            x = self.conv1(x)  # bs 768 7 7
            x = x.reshape(x.shape[0], x.shape[1], -1)  # bs 768 49
            x = x.permute(0, 2, 1)  # bs 49 768

            attribute_feature = self.attr_prompts.unsqueeze(0).expand(B, -1, -1)

            x = torch.cat((
                (self.feature_template + self.clip_positional_embedding[0]).expand(B, -1).view(B, 1, -1),
                attribute_feature.view(B, self.attr_num_tokens, -1),
                x + self.clip_positional_embedding[1:]
            ), dim=1)

        return x

    def vit(self, x, retrieve_feature, stage):
        B = x.shape[0]
        x = self.ln_pre(x)  # bs 51 768
        x = x.permute(1, 0, 2)  # 51 bs 768

        # Insert cross attention after certain layers
        for i, block in enumerate(self.transformer.resblocks):
            if i == self.cfg.insert_layer:  # Insert in middle
                attr_query = x[1:self.attr_num_tokens + 1, :, :]  # attr_num_tokens, bs, 768

                retrieve_feature = retrieve_feature.permute(1, 0, 2)  # k, bs,512

                # Cross attention between attributes and image features
                attribute_feature = self.generator(attr_query, retrieve_feature)
                attribute_feature = self.gen_ln(attribute_feature)

                # Combine with original features
                x = torch.cat((
                    x[0:1, :, :],  # clstoken [1, bs, 768]
                    attribute_feature,  # attrtoken [attr_num, bs, 768]
                    x[self.attr_num_tokens + 1:, :, :]  # image patch tokens [49, bs, 768]
                ), dim=0)
            if i < self.cfg.lora_layer:
                x = block(x, use_lora=True)
            else:
                x = block(x)

        x = x.permute(1, 0, 2)  # bs 51 768
        attr_token = self.attr_projector(x[:, 1:self.attr_num_tokens + 1, :])  # bs, attr_num_tokens, 512
        cls = self.ln_post(x[:, self.cfg.token_idx, :])  # token 0
        cls = cls @ self.feature_proj
        if stage == 2:
            # sum the weight of average the attr token and cls
            cls = cls + self.cfg.attr_weight * attr_token.mean(dim=1)  # bs,768

        return cls, attr_token

    def image_encoder(self, image, dom_id, stage):
        k = self.cfg.topk_attr
        x = self.incorporate_prompt(image, dom_id, stage)

        # get the most similar k index of attribute bank as retrieve attribute feature while testing
        original_image_feature = self.encode_image(image)  # batch, 512
        original_image_feature = original_image_feature / original_image_feature.norm(dim=-1, keepdim=True)  # bs,512

        # Calculate cosine similarity between image features and attribute bank
        similarity = F.cosine_similarity(original_image_feature.unsqueeze(1),
                                         self.attribute_npy_bank.to(self.device), dim=2)  # bs x bank_size

        # Get top k similar indices
        _, topk_indices = torch.topk(similarity, k, dim=1)  # bs x k

        # Gather the corresponding attribute features
        retrieve_attr_feature = torch.stack(
            [self.attribute_npy_bank[indices] for indices in topk_indices])  # bs x k x 512

        x, attr_token = self.vit(x, retrieve_attr_feature, stage)
        return x, attr_token, retrieve_attr_feature

    def forward(self, image, domain_name, class_name, stage):  # bt 3, 244, 244
        # cls_id = utils.numeric_classes(class_name, self.dict_clss)
        dom_id = utils.numeric_classes(domain_name, self.dict_doms)

        image_features, attr_token, attr_feature = self.image_encoder(image, dom_id, stage)  # batch, 512

        if self.cfg.tp_N_CTX != -1:
            text_prompts = self.text_prompt_learner()  # tr_cls,77,512
            tokenized_prompts = self.tokenized_prompts  # tr_cls,77
            text_features = self.text_encoder(text_prompts, tokenized_prompts)  # tr_cls,512
        else:
            text_template = torch.cat([clip.tokenize(f"a photo of a {c}") for c in class_name]).to(self.device)
            text_features = self.text_encoder(text_template)
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)  # bs,512
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)  # tr_cls,512
        return image_features, text_features, attr_token, attr_feature

    def load_clip(self):
        backbone_name = self.cfg.clip_backbone
        print(f"=======load CLIP:{backbone_name}=========")
        url = clip._MODELS[backbone_name]
        model_path = clip._download(url)

        try:
            # loading JIT archive
            model = torch.jit.load(model_path, map_location=self.device).eval()
            state_dict = None

        except RuntimeError:
            state_dict = torch.load(model_path, map_location=self.device)

        model = clip.build_model(state_dict or model.state_dict())
        return model.float().to(self.device)

    def load_lora_clip(self):
        backbone_name = self.cfg.clip_backbone
        print(f"=======load CLIP:{backbone_name}=========")
        url = clip._MODELS[backbone_name]
        model_path = clip._download(url)

        try:
            # loading JIT archive
            model = torch.jit.load(model_path, map_location=self.device).eval()
            state_dict = None

        except RuntimeError:
            state_dict = torch.load(model_path, map_location=self.device)

        model = clip.build_lora_model(state_dict or model.state_dict(), self.cfg.lora_layer, self.cfg.lora_r)
        return model.float().to(self.device)