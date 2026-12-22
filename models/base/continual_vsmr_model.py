"""VSMR V1.0: frozen ViT, one shared Prompt, and Global-Context prototypes."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .vsmr_modules import FrozenViTBackbone


class PromptGuidedVisualContext(nn.Module):
    """A single shared visual query maps image patches and class tokens identically."""

    def __init__(self, embed_dim=768, temperature=1.0):
        super().__init__()
        if int(embed_dim) <= 0 or float(temperature) <= 0:
            raise ValueError("embed_dim and temperature must be positive.")
        self.embed_dim = int(embed_dim)
        self.temperature = float(temperature)
        self.cosine_attention = True
        self.shared_prompt = nn.Parameter(torch.empty(1, self.embed_dim))
        nn.init.trunc_normal_(self.shared_prompt, std=0.02)
        self.query_projection = nn.Linear(self.embed_dim, self.embed_dim, bias=False)
        self.key_projection = nn.Linear(self.embed_dim, self.embed_dim, bias=False)
        self.value_projection = nn.Linear(self.embed_dim, self.embed_dim, bias=False)
        self.global_projection = nn.Linear(self.embed_dim, self.embed_dim, bias=False)

    def project_tokens(self, tokens):
        if tokens.ndim != 3 or tokens.shape[-1] != self.embed_dim or tokens.shape[1] < 1:
            raise ValueError("Expected non-empty token features [B,N,D].")
        keys = self.key_projection(tokens)
        if self.cosine_attention:
            keys = F.normalize(keys.float(), dim=-1)
        return keys, self.value_projection(tokens)

    def aggregate(self, keys, values, weights=None):
        if keys.ndim != 3 or values.shape != keys.shape:
            raise ValueError("Keys and values must have matching [B,N,D] shapes.")
        if keys.shape[-1] != self.embed_dim or keys.shape[1] < 1:
            raise ValueError("Projected token dimensions are invalid.")
        query = self.query_projection(self.shared_prompt).squeeze(0)
        # Inputs are unit-length ViT features. The usual 1/sqrt(D) on their
        # raw projections can make the softmax nearly uniform. Scale cosine
        # logits by sqrt(D) so random unit-vector logits have O(1) variance.
        # Projected keys are normalized once, including in the increment cache.
        if self.cosine_attention:
            query = F.normalize(query.float(), dim=0) * self.embed_dim
        logits = torch.einsum("d,bnd->bn", query.float(), keys.float())
        logits = logits / (math.sqrt(self.embed_dim) * self.temperature)
        if weights is not None:
            if weights.ndim == 1:
                weights = weights.unsqueeze(0).expand(keys.shape[0], -1)
            if weights.shape != keys.shape[:2]:
                raise ValueError("Token weights must have shape [B,N] or [N].")
            if torch.any(weights <= 0) or not torch.isfinite(weights).all():
                raise ValueError("Token weights must be finite and strictly positive.")
            logits = logits + weights.float().clamp_min(1e-12).log()
        attention = torch.softmax(logits, dim=-1)
        context = torch.einsum("bn,bnd->bd", attention, values.float())
        return F.normalize(context, p=2, dim=-1), attention

    def forward(self, cls_features, patch_features):
        if cls_features.ndim != 2 or cls_features.shape[-1] != self.embed_dim:
            raise ValueError("Expected CLS features [B,D].")
        if patch_features.ndim != 3 or patch_features.shape[0] != cls_features.shape[0]:
            raise ValueError("CLS and Patch batch sizes differ.")
        keys, values = self.project_tokens(patch_features)
        context, attention = self.aggregate(keys, values)
        global_features = F.normalize(self.global_projection(cls_features), dim=-1)
        return global_features, context, attention

    def global_features(self, cls_features):
        return F.normalize(self.global_projection(cls_features), p=2, dim=-1)

    def project_and_aggregate(self, tokens, weights=None):
        keys, values = self.project_tokens(tokens)
        return self.aggregate(keys, values, weights)


class GlobalContextFusion(nn.Module):
    """Convex fusion of global and contextual cosine similarities."""

    def __init__(self, global_init=0.5, score_mode="fused"):
        super().__init__()
        value = float(global_init)
        if not 0.0 < value < 1.0:
            raise ValueError("global_init must be strictly between 0 and 1.")
        if score_mode not in ("fused", "global", "context"):
            raise ValueError("Invalid classification score mode.")
        self.score_mode = score_mode
        self.logit_alpha = nn.Parameter(torch.tensor(math.log(value / (1.0 - value))))

    @property
    def alpha(self):
        if self.score_mode == "global":
            return self.logit_alpha.new_tensor(1.0)
        if self.score_mode == "context":
            return self.logit_alpha.new_tensor(0.0)
        return torch.sigmoid(self.logit_alpha)

    def forward(self, global_scores, context_scores):
        if global_scores.shape != context_scores.shape:
            raise ValueError("Global and Context scores must have equal shapes.")
        # Select the active scores directly (no gradient through the omitted branch).
        if self.score_mode == "global":
            return global_scores
        if self.score_mode == "context":
            return context_scores
        return self.alpha * global_scores + (1.0 - self.alpha) * context_scores


class ContinualVSMRViT(nn.Module):
    """Frozen ViT-B/16 with shared Prompt mapping and Global-Context classifier."""

    def __init__(self, args, encoder=None):
        super().__init__()
        self.backbone = FrozenViTBackbone(pretrained=True, encoder=encoder)
        self.context = PromptGuidedVisualContext(
            embed_dim=self.backbone.embed_dim,
            temperature=float(getattr(args, "vsmr_prompt_temperature", 1.0)),
        )
        self.fusion = GlobalContextFusion(
            global_init=float(getattr(args, "continual_global_init", 0.5)),
            score_mode=getattr(args, "continual_score_mode", "fused"),
        )
        self._incremental_prompt_only = False
        self.backbone.requires_grad_(False)
        self.backbone.eval()

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        if self._incremental_prompt_only:
            self.context.eval()
            self.fusion.eval()
        return self

    def forward_features(self, cls_features, patch_features):
        global_features, context_features, attention = self.context(cls_features, patch_features)
        return {
            "global_features": global_features,
            "context_features": context_features,
            "attention": attention,
        }

    def forward(self, images):
        cls, patches = self.backbone(images)
        output = self.forward_features(cls, patches)
        output["cls_features"] = cls
        output["patch_features"] = patches
        return output

    def freeze_for_incremental(self):
        self._incremental_prompt_only = True
        for parameter in self.parameters():
            parameter.grad = None
            parameter.requires_grad_(False)
        self.context.shared_prompt.requires_grad_(True)
        self.eval()
        self.assert_incremental_parameter_contract()

    def assert_incremental_parameter_contract(self):
        trainable = [
            name for name, parameter in self.named_parameters() if parameter.requires_grad
        ]
        if trainable != ["context.shared_prompt"]:
            raise RuntimeError(
                "Only context.shared_prompt may be trainable; got {}.".format(trainable)
            )
