"""
 Copyright (c) 2023, salesforce.com, inc.
 All rights reserved.
 SPDX-License-Identifier: BSD-3-Clause
 For full license text, see the LICENSE file in the repo root or https://opensource.org/licenses/BSD-3-Clause
"""
import logging

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.cuda.amp import autocast as autocast
from torch.nn import functional as F

from lavis.common.registry import registry
from lavis.models.base_model import all_gather_with_grad, concat_all_gather
from lavis.models.blip2_models.blip2 import (
    Blip2Base,
    compute_sim_matrix,
    disabled_train,
)
from lavis.models.blip_models.blip_outputs import BlipOutput, BlipOutputFeatures
from sklearn.cluster import KMeans

def bbox_to_patch_mask(bboxes: list, image_size=224, patch_size=14, device='cpu') -> torch.Tensor:
    batch_masks = []
    num_patches_per_side = image_size // patch_size
    num_total_patches = 1 + num_patches_per_side**2
    for bbox in bboxes:
        mask_1d = torch.zeros(num_total_patches, device=device)
        if bbox is None:
            batch_masks.append(mask_1d)
            continue
        patch_x1 = max(0, int(bbox[0] // patch_size))
        patch_y1 = max(0, int(bbox[1] // patch_size))
        patch_x2 = min(num_patches_per_side, int((bbox[2] + patch_size - 1) // patch_size))
        patch_y2 = min(num_patches_per_side, int((bbox[3] + patch_size - 1) // patch_size))
        for i in range(patch_y1, patch_y2):
            for j in range(patch_x1, patch_x2):
                patch_index = i * num_patches_per_side + j + 1
                if patch_index < num_total_patches:
                    mask_1d[patch_index] = 1.0
        batch_masks.append(mask_1d)
    return torch.stack(batch_masks)

class ContextualReasoningModule(nn.Module):
    def __init__(self, input_dim: int, nhead: int = 8, num_encoder_layers: int = 2, hidden_dim: int = 512):
        super().__init__()
        self.cls_token = nn.Parameter(torch.randn(1, 1, input_dim))
        encoder_layer = nn.TransformerEncoderLayer(d_model=input_dim, nhead=nhead, batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_encoder_layers)
        self.output_head = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1))
        self.activation = nn.Softplus()

    def forward(self, fused_features: torch.Tensor) -> torch.Tensor:
        cls_token_expanded = self.cls_token.expand(fused_features.shape[0], -1, -1)
        input_sequence = torch.cat([cls_token_expanded, fused_features], dim=1)
        transformer_output = self.transformer_encoder(input_sequence)
        output = self.output_head(transformer_output[:, 0])
        return self.activation(output)

@registry.register_model("shapephys")
class Blip2QformerCir(Blip2Base):
    """
    BLIP2 first-stage model with Q-former and ViT.
    Supported model types:
        - pretrained: pretrained model with vit-g
        - pretrain_vitL: pretrained model with vit-large
        - coco: fintuned model on coco
    """

    PRETRAINED_MODEL_CONFIG_DICT = {
        "pretrain": "configs/models/blip2/blip2_pretrain.yaml",
        "pretrain_vitL": "configs/models/blip2/blip2_pretrain_vitL.yaml",
        "coco": "configs/models/blip2/blip2_coco.yaml",
    }

    def __init__(
        self,
        vit_model="eva_clip_g",
        img_size=224,
        drop_path_rate=0,
        use_grad_checkpoint=False,
        vit_precision="fp16",
        freeze_vit=True,
        num_query_token=32,
        cross_attention_freq=2,
        embed_dim=256,
        max_txt_len=32,
    ):
        super().__init__()

        self.tokenizer = self.init_tokenizer()
        self.visual_encoder, self.ln_vision = self.init_vision_encoder(
            vit_model, img_size, drop_path_rate, use_grad_checkpoint, vit_precision
        )
        if freeze_vit:
            for name, param in self.visual_encoder.named_parameters():
                param.requires_grad = False
            self.visual_encoder = self.visual_encoder.eval()
            self.visual_encoder.train = disabled_train
            logging.info("freeze vision encoder")
        self.Qformer, self.query_tokens = self.init_Qformer(
            num_query_token, self.visual_encoder.num_features, cross_attention_freq
        )
        self.Qformer.resize_token_embeddings(len(self.tokenizer))
        state_dict = self.Qformer.state_dict()
        for name, param in self.Qformer.named_parameters():
            if "_query" in name:
                key_orig = name.replace("_query", "")
                param.data.copy_(state_dict[key_orig])

        self.vision_proj = nn.Linear(self.Qformer.config.hidden_size, embed_dim)
        self.text_proj = nn.Linear(self.Qformer.config.hidden_size, embed_dim)

        self.itm_head = nn.Linear(self.Qformer.config.hidden_size, 2)

        self.temp = 0.07
        self.temp_kl = nn.Parameter(0.07 * torch.ones([]))

        self.max_txt_len = max_txt_len
        self.prompt_tokens = nn.Parameter(
            torch.zeros(1, num_query_token, self.Qformer.config.hidden_size)
        )
        self.prompt_tokens.data.normal_(mean=0.0, std=self.Qformer.config.initializer_range)
        
        self.init_psd_modules(embed_dim=embed_dim)
        
        self.local_weight = nn.Parameter(torch.ones(num_query_token))
        qformer_config = self.Qformer.config
        self.crm_module = ContextualReasoningModule(
            input_dim=qformer_config.hidden_size,
            hidden_dim=512
        )
        self.num_probe_token = 8
        self.contextual_probe_tokens = nn.Parameter(
            torch.zeros(1, self.num_probe_token, qformer_config.hidden_size)
        )
        self.contextual_probe_tokens.data.normal_(mean=0.0, std=qformer_config.initializer_range)
        
        self.patch_size = 14
        
    def init_psd_modules(self, embed_dim=256, dropout=0.1):
        vit_dim = 1408
        self.ln_freq = nn.LayerNorm(vit_dim)

        def make_proj(in_dim, out_dim):
            return nn.Sequential(
                nn.Conv1d(in_dim, in_dim // 2, 1, bias=False),
                nn.Tanh(),
                nn.Dropout(dropout),                     
                nn.Conv1d(in_dim // 2, out_dim, 1, bias=False),
                nn.Dropout(dropout)                   
            )

        self.proj_LL = make_proj(vit_dim, embed_dim)
        self.proj_HL = make_proj(vit_dim, embed_dim)
        self.proj_LH = make_proj(vit_dim, embed_dim)
        self.proj_HH = make_proj(vit_dim, embed_dim)

        self.audit_W_q = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.Dropout(dropout)
        )
        self.audit_W_k = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.Dropout(dropout)
        )
        self.audit_W_v = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.Dropout(dropout)
        )

        self.intent_mlp = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.LeakyReLU(), 
            nn.Dropout(dropout),                         
            nn.Linear(embed_dim, embed_dim)
        )

        self.up_proj = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.Dropout(dropout)
        )
        self.gate_net = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
            nn.Dropout(dropout)
        )

        nn.init.xavier_uniform_(self.intent_mlp[0].weight)
        nn.init.zeros_(self.intent_mlp[-1].weight)
        nn.init.zeros_(self.intent_mlp[-1].bias)

        nn.init.zeros_(self.up_proj[0].weight)
        nn.init.zeros_(self.up_proj[0].bias)
        nn.init.xavier_uniform_(self.gate_net[0].weight)
        nn.init.zeros_(self.gate_net[0].bias)

        self.gamma = nn.Parameter(torch.ones([]) * 0.5)

    def extract_wavelet_fingerprints(self, image_embeds):
        B, N, C = image_embeds.shape
        patch_embeds = image_embeds[:, 1:, :] 
        H_dim = W_dim = int(patch_embeds.shape[1] ** 0.5) 
        x = patch_embeds.permute(0, 2, 1).view(B, C, H_dim, W_dim)
        
        LL = F.avg_pool2d(x, kernel_size=2, stride=2) 
        upsampled = F.interpolate(LL, size=(H_dim, W_dim), mode='nearest')
        high_freq = x - upsampled 
        
        f_st_raw = torch.mean(LL, dim=(2, 3)) 
        f_st = self.proj_LL(self.ln_freq(f_st_raw).unsqueeze(-1)).squeeze(-1)         
        
        hf_1 = F.adaptive_max_pool2d(high_freq, (1, 1)).view(B, -1)
        f_hl = self.proj_HL(self.ln_freq(hf_1).unsqueeze(-1)).squeeze(-1)
        
        hf_2 = F.adaptive_avg_pool2d(torch.abs(high_freq), (1, 1)).view(B, -1)
        f_lh = self.proj_LH(self.ln_freq(hf_2).unsqueeze(-1)).squeeze(-1)
        
        high_freq_safe = torch.clamp(torch.abs(high_freq), min=1e-6)
        hf_3 = torch.logsumexp(high_freq_safe.view(B, C, -1), dim=-1)
        f_hh = self.proj_HH(self.ln_freq(hf_3).unsqueeze(-1)).squeeze(-1)
        
        F_tokens = torch.stack([f_st, f_hl, f_lh, f_hh], dim=1) 
        return F_tokens
    
    def calculate_harmony(self, F_r, F_t, text_emb):
        delta_E_vis = torch.abs(F_t - F_r) 
        
        Q = self.audit_W_q(text_emb).unsqueeze(1) 
        K = self.audit_W_k(F_r)                   
        V = self.audit_W_v(F_r)                   
        
        attn_logits = torch.matmul(Q, K.transpose(-2, -1)) / (text_emb.shape[-1] ** 0.5)
        alpha = F.softmax(attn_logits, dim=-1) 
        C_ctx = torch.matmul(alpha, V).squeeze(1) 
        
        combined = torch.cat([text_emb, C_ctx], dim=-1) 
        delta_E_text_flat = self.intent_mlp(combined) 
        delta_E_text = delta_E_text_flat.unsqueeze(1).expand(-1, 4, -1) 
        
        dist = torch.norm(delta_E_text - delta_E_vis, p=2, dim=-1) 
        weighted_dist = (alpha.squeeze(1) * dist).sum(dim=-1, keepdim=True) 
        
        H_raw = torch.exp(-self.gamma * weighted_dist) 
        H = H_raw
        
        return H, alpha, delta_E_vis, delta_E_text
    
    def kl_div(self, x1, y1, x2, y2, t):
        x1 = F.normalize(x1, p=2, dim=-1)
        y1 = F.normalize(y1, p=2, dim=-1)
        x2 = F.normalize(x2, p=2, dim=-1)
        y2 = F.normalize(y2, p=2, dim=-1)

        x1_y1 = torch.mm(x1, y1.T) / t
        x2_y2 = torch.mm(x2, y2.T) / t

        log_soft_x1 = F.log_softmax(x1_y1, dim=1)
        soft_x2 = F.softmax(torch.autograd.Variable(x2_y2), dim=1)
        kl = F.kl_div(log_soft_x1, soft_x2, reduction='batchmean')

        return kl

    def rectify_features(self, Q_base, H, alpha, delta_E_vis):
        P_vis = self.up_proj(delta_E_vis) 
        P_vis_aggregated = torch.matmul(alpha, P_vis).squeeze(1) 
        
        gate_input = torch.cat([P_vis_aggregated, Q_base], dim=-1)
        G = H * torch.sigmoid(self.gate_net(gate_input)) 
        
        Q_norm = F.normalize(Q_base, dim=-1)
        proj_coeff = (P_vis_aggregated * Q_norm).sum(dim=-1, keepdim=True)
        P_orthogonal = P_vis_aggregated - proj_coeff * Q_norm
        
        Q_hat = Q_base + G * P_orthogonal
        return Q_hat, G

    def structural_alignment_constraint(self, H, delta_E_text, delta_E_vis):
        loss_path_a = H * F.mse_loss(delta_E_text, delta_E_vis.detach(), reduction='none').mean(dim=(1,2), keepdim=True)
        
        loss_intent = (delta_E_text ** 2).mean(dim=(1,2), keepdim=True)
        P_prior = delta_E_vis.mean(dim=0, keepdim=True).detach() 
        loss_vis_prior = ((delta_E_vis - P_prior) ** 2).mean(dim=(1,2), keepdim=True)
        
        loss_path_b = (1.0 - H) * (loss_intent + loss_vis_prior)
        
        loss_phy = (loss_path_a + loss_path_b).mean()
        return loss_phy
    
    def robust_infoNCE(self, query, target, H=None):
        query=query.unsqueeze(1).unsqueeze(1)
        target=target.permute(0, 2, 1)   
        x = torch.matmul(query,target).squeeze().to(query.device)
        sim_matrix,_ = x.max(-1)
        
        eps = 1e-7
        scores = (sim_matrix / self.temp).exp()
        i2t = scores / (scores.sum(1, keepdim=True) + eps)
        
        randn, eye = torch.rand_like(scores), torch.eye(scores.shape[0]).cuda()
        randn[eye > 0] = randn.min(dim=1)[0] - 1
        n = scores.shape[0]
        self.ratio = 0
        num = n - 1 if self.ratio <= 0 or self.ratio >= 1 else int(self.ratio * n)
        V, K = randn.topk(num, dim=1)
        mask = torch.zeros_like(scores)
        mask[torch.arange(n).reshape([-1, 1]).cuda(), K] = 1.

        loss_raw = -((1. - i2t + eps).log() * mask).sum(1).mean()
        if H is not None:
            loss_per_sample = -((1. - i2t + eps).log() * mask).sum(1) # (B,)
            loss = (loss_per_sample * H.view(-1)).mean()
        else:
            loss = loss_raw
            
        return loss


    def forward(self, samples, device, current_epoch=0):
        image = samples["image"]
        target = samples["target"]
        text = samples["text_input"]

        with torch.no_grad():
             image_embeds = self.ln_vision(self.visual_encoder(image))
             if self.training:
                 target_embeds = self.ln_vision(self.visual_encoder(target))
             else:
                 target_embeds = image_embeds 

        text_tokens = self.tokenizer(
            text,
            padding="max_length",
            truncation=True,
            max_length=self.max_txt_len,
            return_tensors="pt",
        ).to(image.device)
        
        image_atts = torch.ones(image_embeds.size()[:-1], dtype=torch.long).to(image.device)
        query_tokens = self.query_tokens.expand(image_embeds.shape[0], -1, -1)
        query_atts = torch.ones(query_tokens.size()[:-1], dtype=torch.long).to(image.device)
        attention_mask = torch.cat([query_atts, text_tokens.attention_mask], dim=1)

        reference_bbox = samples.get("reference_bbox", None)
        is_highlighting = reference_bbox is not None and any(b is not None for b in reference_bbox)
        attention_bias = None

        if is_highlighting:
            probe_tokens = self.contextual_probe_tokens.expand(image_embeds.shape[0], -1, -1)
            probe_atts = torch.ones(probe_tokens.size()[:-1], dtype=torch.long).to(device)
            pre_fusion_atts = torch.cat([probe_atts, text_tokens.attention_mask], dim=1)
            
            pre_fusion_output = self.Qformer.bert(
                text_tokens.input_ids,
                query_embeds=probe_tokens,
                attention_mask=pre_fusion_atts,
                encoder_hidden_states=image_embeds,
                encoder_attention_mask=image_atts,
                return_dict=True,
            )
            
            adaptive_bias_scalar = self.crm_module(pre_fusion_output.last_hidden_state[:, :self.num_probe_token, :])
            batch_patch_mask = bbox_to_patch_mask(reference_bbox, patch_size=self.patch_size, device=device)
            attention_bias = (adaptive_bias_scalar * batch_patch_mask).unsqueeze(1).unsqueeze(1)

        fusion_output = self.Qformer.bert(
            text_tokens.input_ids,
            query_embeds=query_tokens,
            attention_mask=attention_mask,
            encoder_hidden_states=image_embeds,
            encoder_attention_mask=image_atts,
            return_dict=True,
            attention_bias=attention_bias, 
        )
        
        fusion_feats = F.normalize(
            self.text_proj(fusion_output.last_hidden_state[:, 32, :]), dim=-1
        )

        if self.training:
            with torch.no_grad():
                F_r = self.extract_wavelet_fingerprints(image_embeds)
                F_t = self.extract_wavelet_fingerprints(target_embeds)

            H, alpha, delta_E_vis, delta_E_text = self.calculate_harmony(F_r, F_t, fusion_feats)

            if current_epoch < 0:
                H_usage = torch.ones_like(H).detach() 
                loss_phy = torch.tensor(0.0).to(device)
            else:
                loss_phy = self.structural_alignment_constraint(H, delta_E_text, delta_E_vis)
                H_usage = H 

            Q_final, G = self.rectify_features(fusion_feats, H_usage, alpha, delta_E_vis)
            Q_stu, G = self.rectify_features(fusion_feats, H_usage, alpha, delta_E_text)

            target_atts = torch.ones(target_embeds.size()[:-1], dtype=torch.long).to(image.device)
            target_output = self.Qformer.bert(
                query_embeds=query_tokens,
                encoder_hidden_states=target_embeds,
                encoder_attention_mask=target_atts,
                use_cache=True,
                return_dict=True,
            )
            target_feats = F.normalize(
                self.vision_proj(target_output.last_hidden_state), dim=-1
            )

            if target_feats.shape[1] > 32:
                target_pooled = target_feats[:, 32, :]
            else:
                target_pooled = target_feats[:, 0, :] 
            
            loss_kl = self.kl_div(Q_stu, target_pooled, Q_final, target_pooled, self.temp_kl)
            Negative_oriented = self.robust_infoNCE(fusion_feats, target_feats, H=None)
            Rectification_oriented = self.robust_infoNCE(Q_final, target_feats, H=H_usage)
            loss_all = 0.05 * loss_kl + 3 * Rectification_oriented + 1 * loss_phy + 2 * Negative_oriented
            
            return {
                'loss_all': loss_all,
                'Negative_oriented': Negative_oriented, 
                'loss_kl': 0.1 * loss_kl, 
                'Rectification_oriented': 2 * Rectification_oriented, 
                'loss_phy':  loss_phy
            }
        else:
            return None
            
    @torch.no_grad()
    def generate(
        self,
        samples,
        use_nucleus_sampling=False,
        num_beams=3,
        max_length=30,
        min_length=10,
        top_p=0.9,
        repetition_penalty=1.0,
    ):
        """
        Args:
            samples (dict): A dictionary containing the following keys:
                - image (torch.Tensor): A tensor of shape (batch_size, 3, H, W)
            use_nucleus_sampling (bool): Whether to use nucleus sampling. If False, use top-k sampling.
            num_beams (int): Number of beams for beam search. 1 means no beam search.
            max_length (int): The maximum length of the sequence to be generated.
            min_length (int): The minimum length of the sequence to be generated.
            top_p (float): The cumulative probability for nucleus sampling.
            repetition_penalty (float): The parameter for repetition penalty. 1.0 means no penalty.
            num_captions (int): Number of captions to be generated for each image.
        Returns:
            captions (list): A list of strings of length batch_size * num_captions.
        """
        image = samples["image"]
        image_embeds = self.ln_vision(self.visual_encoder(image))

        if not use_nucleus_sampling:
            image_embeds = image_embeds.repeat_interleave(num_beams, dim=0)
        else:
            num_beams = 1
        image_atts = torch.ones(image_embeds.size()[:-1], dtype=torch.long).to(
            image.device
        )

        model_kwargs = {
            "encoder_hidden_states": image_embeds,
            "encoder_attention_mask": image_atts,
        }

        input_ids = (
            torch.LongTensor(image.size(0), 1)
            .fill_(self.tokenizer.bos_token_id)
            .to(image.device)
        )
        query_tokens = self.query_tokens.expand(image_embeds.shape[0], -1, -1)

        outputs = self.Qformer.generate(
            input_ids=input_ids,
            query_embeds=query_tokens,
            max_length=max_length,
            min_length=min_length,
            num_beams=num_beams,
            do_sample=use_nucleus_sampling,
            top_p=top_p,
            eos_token_id=self.tokenizer.sep_token_id,
            pad_token_id=self.tokenizer.pad_token_id,
            **model_kwargs
        )
        captions = self.tokenizer.batch_decode(outputs, skip_special_tokens=True)
        return captions

    def forward_image(self, image):
        image_embeds = self.ln_vision(self.visual_encoder(image))
        image_atts = torch.ones(image_embeds.size()[:-1], dtype=torch.long).to(
            image.device
        )

        query_tokens = self.query_tokens.expand(image_embeds.shape[0], -1, -1)

        query_output = self.Qformer.bert(
            query_embeds=query_tokens,
            encoder_hidden_states=image_embeds,
            encoder_attention_mask=image_atts,
            return_dict=True,
        )
        return query_output.last_hidden_state, image_embeds

    def forward_text(self, text_tokens):
        text_output = self.Qformer.bert(
            text_tokens.input_ids,
            attention_mask=text_tokens.attention_mask,
            return_dict=True,
        )
        return text_output.last_hidden_state[:, 0, :]

    def compute_itm(self, image_inputs, text_ids, text_atts):
        image_atts = torch.ones(image_inputs.size()[:-1], dtype=torch.long).to(
            image_inputs.device
        )
        query_tokens = self.query_tokens.expand(image_inputs.shape[0], -1, -1)
        query_atts = torch.ones(query_tokens.size()[:-1], dtype=torch.long).to(
            image_inputs.device
        )
        attention_mask = torch.cat([query_atts, text_atts], dim=1)
        output_itm = self.Qformer.bert(
            text_ids,
            query_embeds=query_tokens,
            attention_mask=attention_mask,
            encoder_hidden_states=image_inputs,
            encoder_attention_mask=image_atts,
            return_dict=True,
        )
        vl_embeddings = output_itm.last_hidden_state[:, : query_tokens.size(1), :]
        itm_logit = self.itm_head(vl_embeddings)
        itm_logit = itm_logit[:, :, 1].mean(dim=1)
        return itm_logit

    @torch.no_grad()
    def inference(self, reference_embeds, target_feats, text, reference_bbox=None, return_attns=False):
        reference_embeds = reference_embeds.cuda()
        target_feats = target_feats.cuda()
        image_atts = torch.ones(reference_embeds.size()[:-1], dtype=torch.long).to(
            reference_embeds.device
        )
        query_tokens = self.query_tokens.expand(reference_embeds.shape[0], -1, -1)
        query_atts = torch.ones(query_tokens.size()[:-1], dtype=torch.long).to(
            self.device
        )
        text_tokens = self.tokenizer(
            text,
            padding="max_length",
            truncation=True,
            max_length=self.max_txt_len,
            return_tensors="pt",
        ).to(reference_embeds.device)

        attention_mask = torch.cat([query_atts, text_tokens.attention_mask], dim=1)

        is_highlighting = reference_bbox is not None and any(b is not None for b in reference_bbox)
        attention_bias = None
        activation_scalar = None

        if is_highlighting:
            probe_tokens = self.contextual_probe_tokens.expand(reference_embeds.shape[0], -1, -1)
            probe_atts = torch.ones(probe_tokens.size()[:-1], dtype=torch.long).to(self.device)
            pre_fusion_atts = torch.cat([probe_atts, text_tokens.attention_mask], dim=1)
            
            pre_fusion_output = self.Qformer.bert(
                text_tokens.input_ids,
                query_embeds=probe_tokens,
                attention_mask=pre_fusion_atts,
                encoder_hidden_states=reference_embeds,
                encoder_attention_mask=image_atts,
                return_dict=True,
            )
            
            activation_scalar = self.crm_module(pre_fusion_output.last_hidden_state[:, :self.num_probe_token, :])
            batch_patch_mask = bbox_to_patch_mask(reference_bbox, patch_size=self.patch_size, device=self.device)
            attention_bias = (activation_scalar * batch_patch_mask).unsqueeze(1).unsqueeze(1)

        fusion_output = self.Qformer.bert(
            text_tokens.input_ids,
            query_embeds=query_tokens,
            attention_mask=attention_mask,
            encoder_hidden_states=reference_embeds,
            encoder_attention_mask=image_atts,
            return_dict=True,
            output_attentions=return_attns,
            attention_bias=attention_bias
        )

        fusion_feats = F.normalize(
            self.text_proj(fusion_output.last_hidden_state[:, 32, :]), dim=-1
        )

        F_r = self.extract_wavelet_fingerprints(reference_embeds)

        _, alpha, _, delta_E_text = self.calculate_harmony(F_r, F_r, fusion_feats)

        H_inference = torch.ones(delta_E_text.shape[0], 1).to(self.device)

        Q_final, _ = self.rectify_features(fusion_feats, H_inference, alpha, delta_E_text)

        if Q_final.dim() > 2:
            Q_final = Q_final.view(Q_final.size(0), -1)
            
        target_feats_t = target_feats.permute(0, 2, 1) 
        
        sim_matrix_all = torch.einsum('bd, ndt -> bnt', Q_final, target_feats_t) 

        sim_i2t, _ = sim_matrix_all.max(dim=-1)
        sim_i2t = sim_i2t / self.temp

        if activation_scalar is not None:
            return sim_i2t, activation_scalar

        if return_attns:
            return sim_i2t, fusion_output.cross_attentions[6].mean(1)

        return sim_i2t
    
    @torch.no_grad()
    def extract_retrieval_compose(self, img, mod, reference_bbox=None, return_attns=False):

        device = img.device
        
        with self.maybe_autocast():
            image_embeds_frozen = self.ln_vision(self.visual_encoder(img))
        image_embeds_frozen = image_embeds_frozen.float()
        
        reference_embeds = image_embeds_frozen 
        image_atts = torch.ones(reference_embeds.size()[:-1], dtype=torch.long).to(device)

        text_tokens = self.tokenizer(
            mod,
            padding="max_length",
            truncation=True,
            max_length=self.max_txt_len,
            return_tensors="pt",
        ).to(device)

        query_tokens = self.query_tokens.expand(reference_embeds.shape[0], -1, -1)
        query_atts = torch.ones(query_tokens.size()[:-1], dtype=torch.long).to(device)
        attention_mask = torch.cat([query_atts, text_tokens.attention_mask], dim=1)

        is_highlighting = reference_bbox is not None and any(b is not None for b in reference_bbox)
        attention_bias = None

        if is_highlighting:
            probe_tokens = self.contextual_probe_tokens.expand(reference_embeds.shape[0], -1, -1)
            probe_atts = torch.ones(probe_tokens.size()[:-1], dtype=torch.long).to(device)
            pre_fusion_atts = torch.cat([probe_atts, text_tokens.attention_mask], dim=1)
            
            with self.maybe_autocast():
                pre_fusion_output = self.Qformer.bert(
                    text_tokens.input_ids,
                    query_embeds=probe_tokens,
                    attention_mask=pre_fusion_atts,
                    encoder_hidden_states=reference_embeds,
                    encoder_attention_mask=image_atts,
                    return_dict=True,
                )
            adaptive_bias_scalar = self.crm_module(pre_fusion_output.last_hidden_state[:, :self.num_probe_token, :])
            batch_patch_mask = bbox_to_patch_mask(reference_bbox, patch_size=self.patch_size, device=device)
            attention_bias = (adaptive_bias_scalar * batch_patch_mask).unsqueeze(1).unsqueeze(1)

        with self.maybe_autocast():
            fusion_output = self.Qformer.bert(
                text_tokens.input_ids,
                query_embeds=query_tokens,
                attention_mask=attention_mask,
                encoder_hidden_states=reference_embeds,
                encoder_attention_mask=image_atts,
                return_dict=True,
                attention_bias=attention_bias, 
                output_attentions=return_attns
            )
        
        fusion_feats = F.normalize(
            self.text_proj(fusion_output.last_hidden_state[:, 32, :]), dim=-1
        )

        F_r = self.extract_wavelet_fingerprints(reference_embeds)
        
        _, alpha, _, delta_E_text = self.calculate_harmony(F_r, F_r, fusion_feats)
        
        H_inference = torch.ones(delta_E_text.shape[0], 1).to(device)
        
        Q_final, _ = self.rectify_features(fusion_feats, H_inference, alpha, delta_E_text)

        return Q_final

    @torch.no_grad()
    def extract_retrieval_target(self, img):
        with self.maybe_autocast():
            image_embeds_frozen = self.ln_vision(self.visual_encoder(img))
        image_embeds_frozen = image_embeds_frozen.float()
        image_atts = torch.ones(
            image_embeds_frozen.size()[:-1], dtype=torch.long
        ).to(self.device)
        query_tokens = self.query_tokens.expand(
            image_embeds_frozen.shape[0], -1, -1
        )

        query_output = self.Qformer.bert(
            query_embeds=query_tokens,
            encoder_hidden_states=image_embeds_frozen,
            encoder_attention_mask=image_atts,
            return_dict=True,
            output_attentions=True
        )
        image_embeds = query_output.last_hidden_state
        image_features = F.normalize(self.vision_proj(image_embeds), dim=-1)
        return image_features.permute(0, 2, 1)


    @torch.no_grad()
    def extract_target_features(self, image, mode='mean'):
        with self.maybe_autocast():
            image_embeds_frozen = self.ln_vision(self.visual_encoder(image))
        image_embeds_frozen = image_embeds_frozen.float()
        image_atts = torch.ones(
            image_embeds_frozen.size()[:-1], dtype=torch.long
        ).to(self.device)
        query_tokens = self.query_tokens.expand(
            image_embeds_frozen.shape[0], -1, -1
        )

        query_output = self.Qformer.bert(
            query_embeds=query_tokens,
            encoder_hidden_states=image_embeds_frozen,
            encoder_attention_mask=image_atts,
            return_dict=True,
        )
        image_embeds = query_output.last_hidden_state

        # return image_embeds
        image_features = F.normalize(self.vision_proj(image_embeds), dim=-1)
        return image_features, image_embeds_frozen


    @torch.no_grad()
    def extract_features(self, samples, mode="multimodal"):
        """
        Extract features for multimodal or unimodal samples.
        Args:
            samples (dict): A dictionary of samples, containing the following keys:
                - image (torch.Tensor): A tensor of shape (B, C, H, W) containing the image.
                    Raw images should be preprocessed before being passed to feature extractor.
                - text_input (list): A list of strings containing the text, length B.
            mode (str): The mode of feature extraction. Can be either "multimodal", "text" or "image".
                If "multimodal", return image features and multimodal features;
                if "text", return text features;
                if "image", return image features.
                Default: "multimodal".
        Returns:
            BlipOutputFeatures: A BlipOutputFeatures object containing the features.
                See lavis/models/blip_models/blip_outputs.py for more details.
        """
        image = samples.get("image")
        caption = samples.get("text_input")

        # assert mode is one of "image", "text", "multimodal"
        assert mode in [
            "image",
            "text",
            "multimodal",
        ], "mode must be one of 'image', 'text', 'multimodal'"

        # initalize output
        image_embeds, text_embeds, multimodal_embeds = None, None, None
        image_features, text_features = None, None

        if mode == "image":
            assert (
                image is not None
            ), "Image is not provided for mode 'image' or 'multimodal'"
            # return query features
            with self.maybe_autocast():
                image_embeds_frozen = self.ln_vision(self.visual_encoder(image))
            image_embeds_frozen = image_embeds_frozen.float()
            image_atts = torch.ones(
                image_embeds_frozen.size()[:-1], dtype=torch.long
            ).to(self.device)
            query_tokens = self.query_tokens.expand(
                image_embeds_frozen.shape[0], -1, -1
            )

            query_output = self.Qformer.bert(
                query_embeds=query_tokens,
                encoder_hidden_states=image_embeds_frozen,
                encoder_attention_mask=image_atts,
                return_dict=True,
            )
            image_embeds = query_output.last_hidden_state
            image_features = F.normalize(self.vision_proj(image_embeds), dim=-1)

        elif mode == "text":
            assert (
                caption is not None
            ), "text input is None for mode 'text' or 'multimodal'"

            # return text features
            text = self.tokenizer(caption, return_tensors="pt", padding=True).to(
                self.device
            )

            text_output = self.Qformer.bert(
                text.input_ids,
                attention_mask=text.attention_mask,
                return_dict=True,
            )
            text_embeds = text_output.last_hidden_state
            text_features = self.text_proj(text_embeds)
            text_features = F.normalize(text_features, dim=-1)

        elif mode == "multimodal":
            # return multimodel query features
            with self.maybe_autocast():
                image_embeds_frozen = self.ln_vision(self.visual_encoder(image))
            image_embeds_frozen = image_embeds_frozen.float()
            image_atts = torch.ones(
                image_embeds_frozen.size()[:-1], dtype=torch.long
            ).to(self.device)
            query_tokens = self.query_tokens.expand(
                image_embeds_frozen.shape[0], -1, -1
            )
            query_atts = torch.ones(query_tokens.size()[:-1], dtype=torch.long).to(
                self.device
            )

            text = self.tokenizer(caption, return_tensors="pt", padding=True).to(
                self.device
            )
            attention_mask = torch.cat([query_atts, text.attention_mask], dim=1)

            output = self.Qformer.bert(
                text.input_ids,
                query_embeds=query_tokens,
                attention_mask=attention_mask,
                encoder_hidden_states=image_embeds_frozen,
                encoder_attention_mask=image_atts,
                return_dict=True,
            )

            multimodal_embeds = output.last_hidden_state[:, : query_tokens.size(1), :]

        return BlipOutputFeatures(
            image_embeds=image_embeds,
            image_embeds_proj=image_features,
            text_embeds=text_embeds,
            text_embeds_proj=text_features,
            multimodal_embeds=multimodal_embeds,
        )

    @classmethod
    def from_config(cls, cfg):
        vit_model = cfg.get("vit_model", "eva_clip_g")
        img_size = cfg.get("image_size")
        num_query_token = cfg.get("num_query_token")
        cross_attention_freq = cfg.get("cross_attention_freq", 2)

        drop_path_rate = cfg.get("drop_path_rate", 0)
        use_grad_checkpoint = cfg.get("use_grad_checkpoint", False)
        vit_precision = cfg.get("vit_precision", "fp16")
        freeze_vit = cfg.get("freeze_vit", True)

        max_txt_len = cfg.get("max_txt_len", 32)

        model = cls(
            vit_model=vit_model,
            img_size=img_size,
            drop_path_rate=drop_path_rate,
            use_grad_checkpoint=use_grad_checkpoint,
            vit_precision=vit_precision,
            freeze_vit=freeze_vit,
            num_query_token=num_query_token,
            cross_attention_freq=cross_attention_freq,
            max_txt_len=max_txt_len,
        )
        model.load_checkpoint_from_config(cfg)

        return model

    def compute_sim_matrix(self, data_loader, task_cfg):
        """
        Compute similarity i2t, t2i matrix for the given data loader.
        """
        k_test = task_cfg.k_test

        return compute_sim_matrix(model=self, data_loader=data_loader, k_test=k_test)