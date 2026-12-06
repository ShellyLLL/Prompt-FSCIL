"""Visual semantic decomposition modules for the unified FSCIL method.

The legacy VSMR path defaults to a frozen ImageNet-21K ViT-B/16. The
Continual VSMR path can also select the ImageNet-1K fine-tuned ViT-B/16
checkpoint. Shared learnable prompts attend softly to final Patch features
and produce an unordered set of visual semantic components. No hard
assignment, text branch, expert routing, or incremental parameter expansion
is used.
"""
import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from models import model_My


class FrozenViTBackbone(nn.Module):
    """Frozen ViT-B/16 or OpenAI CLIP ViT-B/16 feature extractor.

    The OpenAI CLIP path returns the 768-D pre-projection CLS representation
    (after ln_post) and the 196 768-D Transformer Patch tokens. The CLIP
    visual projection to 512-D is intentionally not applied to either stream.
    """

    CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
    CLIP_STD = (0.26862954, 0.26130258, 0.27577711)

    def __init__(self, pretrained=True, encoder=None, pretrained_weights="imagenet21k",
                 download_root=None):
        super().__init__()
        pretrained_weights = str(pretrained_weights).lower()
        self.pretrained_weights = pretrained_weights
        self._is_openai_clip = pretrained_weights == "openai_clip"

        if self._is_openai_clip:
            if encoder is None:
                if not pretrained:
                    raise ValueError("OpenAI CLIP mode requires the official pretrained weights.")
                try:
                    import clip
                except ImportError as exc:
                    raise ImportError(
                        "OpenAI CLIP is required for --continual_backbone openai_clip. "
                        "Install it with: pip install git+https://github.com/openai/CLIP.git"
                    ) from exc
                load_kwargs = {"device": "cpu", "jit": False}
                if download_root:
                    load_kwargs["download_root"] = os.path.expanduser(str(download_root))
                clip_model, _ = clip.load("ViT-B/16", **load_kwargs)
                encoder = clip_model.visual
                del clip_model
            self.encoder = encoder
            self.architecture = "OpenAI-CLIP-ViT-B/16"
            self.embed_dim = 768
            self.input_size = 224
            self.input_mean = self.CLIP_MEAN
            self.input_std = self.CLIP_STD
            self.input_interpolation = "bicubic"
            # OpenAI's preprocessing resizes the shorter edge to 224, then
            # center-crops 224; this corresponds to crop_pct=1.0 here.
            self.input_crop_pct = 1.0
            self._validate_openai_clip_visual()
        else:
            model_names = {
                "imagenet1k": "vit_base_patch16_224",
                "imagenet21k": "vit_base_patch16_224_in21k",
            }
            if pretrained_weights not in model_names:
                raise ValueError(
                    "pretrained_weights must be 'imagenet1k', 'imagenet21k', or 'openai_clip'."
                )
            if encoder is None:
                model_factory = getattr(model_My, model_names[pretrained_weights])
                self.encoder = model_factory(
                    pretrained=bool(pretrained),
                    num_classes=0,
                    global_pool="token",
                    drop_rate=0.0,
                    attn_drop_rate=0.0,
                    drop_path_rate=0.0,
                )
            else:
                self.encoder = encoder

            self.embed_dim = int(
                getattr(self.encoder, "num_features",
                        getattr(self.encoder, "embed_dim", 768))
            )
            self.architecture = "ViT-B/16"
            self.input_size = 224
            if encoder is None:
                patch_size = getattr(
                    getattr(self.encoder, "patch_embed", None), "patch_size", None
                )
                if isinstance(patch_size, int):
                    patch_size = (patch_size, patch_size)
                elif patch_size is not None:
                    patch_size = tuple(patch_size)
                if (
                    self.embed_dim != 768
                    or len(self.encoder.blocks) != 12
                    or patch_size != (16, 16)
                ):
                    raise RuntimeError(
                        "VSMR requires the repository's pretrained ViT-B/16 "
                        "(patch 16, 768 dimensions and 12 Transformer blocks)."
                    )

            # timm 0.6.12 exposes the resolved checkpoint metadata as default_cfg.
            pretrained_cfg = getattr(self.encoder, "pretrained_cfg", None)
            if not isinstance(pretrained_cfg, dict) or "mean" not in pretrained_cfg:
                pretrained_cfg = getattr(self.encoder, "default_cfg", {})
            if not isinstance(pretrained_cfg, dict):
                pretrained_cfg = {}
            self.input_mean = tuple(float(x) for x in pretrained_cfg.get(
                "mean", (0.5, 0.5, 0.5)
            ))
            self.input_std = tuple(float(x) for x in pretrained_cfg.get(
                "std", (0.5, 0.5, 0.5)
            ))
            self.input_interpolation = str(
                pretrained_cfg.get("interpolation", "bicubic")
            ).lower()
            self.input_crop_pct = float(pretrained_cfg.get("crop_pct", 0.9))

        if len(self.input_mean) != 3 or len(self.input_std) != 3:
            raise RuntimeError("Backbone preprocessing must define RGB mean/std.")
        if any(value <= 0 for value in self.input_std):
            raise RuntimeError("Backbone preprocessing standard deviations must be positive.")
        if not 0.0 < self.input_crop_pct <= 1.0:
            raise RuntimeError("Backbone preprocessing crop_pct must be in (0,1].")

        for parameter in self.encoder.parameters():
            parameter.requires_grad_(False)
        self.encoder.eval()

    def _validate_openai_clip_visual(self):
        required = (
            "conv1", "class_embedding", "positional_embedding", "ln_pre",
            "transformer", "ln_post", "proj",
        )
        missing = [name for name in required if not hasattr(self.encoder, name)]
        if missing:
            raise RuntimeError(
                "Expected the official OpenAI CLIP ViT visual tower; missing {}."
                .format(", ".join(missing))
            )
        conv = self.encoder.conv1
        patch_kernel = tuple(conv.kernel_size)
        patch_stride = tuple(conv.stride)
        position = self.encoder.positional_embedding
        blocks = getattr(self.encoder.transformer, "resblocks", None)
        projection = self.encoder.proj
        resolution = int(getattr(self.encoder, "input_resolution", 224))
        if (
            int(self.encoder.class_embedding.numel()) != 768
            or patch_kernel != (16, 16)
            or patch_stride != (16, 16)
            or tuple(position.shape) != (197, 768)
            or blocks is None
            or len(blocks) != 12
            or projection is None
            or tuple(projection.shape) != (768, 512)
            or resolution != 224
        ):
            raise RuntimeError(
                "Expected OpenAI CLIP ViT-B/16 (224px, 16px patches, "
                "12 blocks, 768-D width, 512-D projection)."
            )

    def train(self, mode=True):
        super().train(mode)
        self.encoder.eval()
        return self

    @torch.no_grad()
    def forward(self, images):
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError("Expected RGB images with shape [B,3,H,W].")
        if tuple(images.shape[-2:]) != (self.input_size, self.input_size):
            raise ValueError(
                "The frozen {} requires {}x{} images.".format(
                    self.architecture, self.input_size, self.input_size
                )
            )

        if self._is_openai_clip:
            # This follows OpenAI CLIP's visual forward up to the Transformer
            # output. ln_post is applied to CLS exactly as in CLIP; visual.proj
            # is deliberately omitted to retain VSMR's 768-D feature contract.
            visual = self.encoder
            x = visual.conv1(images.to(dtype=visual.conv1.weight.dtype))
            x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)
            class_token = visual.class_embedding.to(
                device=x.device, dtype=x.dtype
            ).reshape(1, 1, -1).expand(x.shape[0], 1, -1)
            x = torch.cat([class_token, x], dim=1)
            x = x + visual.positional_embedding.to(device=x.device, dtype=x.dtype)
            x = visual.ln_pre(x)
            x = visual.transformer(x.permute(1, 0, 2)).permute(1, 0, 2)
            global_features = visual.ln_post(x[:, 0, :])
            patch_features = x[:, 1:, :]
            if patch_features.shape[1:] != (196, 768):
                raise RuntimeError(
                    "OpenAI CLIP ViT-B/16 must return 196 Patch tokens of width 768; "
                    "got {}.".format(tuple(patch_features.shape))
                )
            return (
                F.normalize(global_features.float(), p=2, dim=-1),
                F.normalize(patch_features.float(), p=2, dim=-1),
            )

        tokens = self.encoder.patch_embed(images)
        tokens = self.encoder._pos_embed(tokens)
        for block in self.encoder.blocks:
            tokens = block(tokens)
        tokens = self.encoder.norm(tokens)

        global_features = F.normalize(tokens[:, 0], p=2, dim=-1)
        patch_features = F.normalize(tokens[:, 1:], p=2, dim=-1)
        if patch_features.shape[1] == 0:
            raise RuntimeError("The ViT backbone returned no Patch features.")
        return global_features, patch_features

class VisualSemanticDecomposer(nn.Module):
    """Shared soft prompts that pool Patch features into unordered parts."""

    def __init__(self, embed_dim=768, num_parts=6, temperature=1.0):
        super().__init__()
        if int(embed_dim) <= 0 or int(num_parts) < 2:
            raise ValueError("embed_dim must be positive and num_parts >= 2.")
        if float(temperature) <= 0:
            raise ValueError("Prompt attention temperature must be positive.")
        self.embed_dim = int(embed_dim)
        self.num_parts = int(num_parts)
        self.temperature = float(temperature)

        self.shared_prompts = nn.Parameter(
            torch.empty(self.num_parts, self.embed_dim)
        )
        nn.init.trunc_normal_(self.shared_prompts, std=0.02)

        self.query_projection = nn.Linear(
            self.embed_dim, self.embed_dim, bias=False
        )
        self.key_projection = nn.Linear(
            self.embed_dim, self.embed_dim, bias=False
        )
        self.value_projection = nn.Linear(
            self.embed_dim, self.embed_dim, bias=False
        )
        self.global_projection = nn.Linear(
            self.embed_dim, self.embed_dim, bias=False
        )

    def forward(self, cls_features, patch_features):
        if cls_features.ndim != 2 or patch_features.ndim != 3:
            raise ValueError("Expected CLS [B,D] and Patch [B,N,D] features.")
        batch_size, num_patches, feature_dim = patch_features.shape
        if feature_dim != self.embed_dim:
            raise ValueError("Patch feature dimension does not match VSMR.")
        if cls_features.shape != (batch_size, self.embed_dim):
            raise ValueError("CLS and Patch feature dimensions do not match.")

        queries = self.query_projection(self.shared_prompts)
        keys = self.key_projection(patch_features)
        values = self.value_projection(patch_features)

        attention_logits = torch.einsum(
            "kd,bnd->bkn", queries, keys
        ) / (math.sqrt(self.embed_dim) * self.temperature)
        attention = torch.softmax(attention_logits, dim=-1)

        local_parts = torch.bmm(attention, values)
        local_parts = F.normalize(local_parts, p=2, dim=-1)
        global_features = F.normalize(
            self.global_projection(cls_features), p=2, dim=-1
        )
        return global_features, local_parts, attention


class ReliabilityGate(nn.Module):
    """Learned component-wise transfer reliability gate.

    Inputs are entirely visual: novel component, retrieved base component,
    their interaction/difference, retrieval confidence/ambiguity, support
    dispersion, and the number of support shots.
    """

    def __init__(self, embed_dim=768, hidden_dim=None):
        super().__init__()
        embed_dim = int(embed_dim)
        hidden_dim = int(hidden_dim or max(128, embed_dim // 2))
        input_dim = 4 * embed_dim + 5
        self.input_dim = input_dim
        self.network = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        # Conservative initial transfer; the gate is subsequently learned
        # from pseudo-incremental classification episodes.
        nn.init.constant_(self.network[-1].bias, -1.5)

    @staticmethod
    def _scalar_feature(value, reference, name):
        if value is None:
            return torch.zeros_like(reference)
        if not torch.is_tensor(value):
            value = reference.new_tensor(float(value))
        else:
            value = value.to(device=reference.device, dtype=reference.dtype)
        if value.ndim == 0:
            return value.expand_as(reference)
        if value.ndim == 1 and value.shape[0] == reference.shape[0]:
            return value[:, None].expand_as(reference)
        if value.shape != reference.shape:
            raise ValueError("{} must be scalar, [C], or [C,K].".format(name))
        return value

    def forward(self, novel, retrieved, mean_similarity, similarity_margin,
                retrieval_entropy, support_variance=None, shots=1):
        if novel.ndim != 3 or retrieved.shape != novel.shape:
            raise ValueError("Gate inputs must share [C,K,D] shapes.")
        reference = mean_similarity
        margin = self._scalar_feature(
            similarity_margin, reference, "similarity_margin"
        )
        entropy = self._scalar_feature(
            retrieval_entropy, reference, "retrieval_entropy"
        )
        variance = self._scalar_feature(
            support_variance, reference, "support_variance"
        )
        shot_values = self._scalar_feature(shots, reference, "shots")
        log_shots = shot_values.clamp_min(1.0).log()

        features = torch.cat([
            novel,
            retrieved,
            novel * retrieved,
            (novel - retrieved).abs(),
            reference.unsqueeze(-1),
            margin.unsqueeze(-1),
            entropy.unsqueeze(-1),
            variance.unsqueeze(-1),
            log_shots.unsqueeze(-1),
        ], dim=-1)
        if features.shape[-1] != self.input_dim:
            raise RuntimeError("Reliability gate feature dimension mismatch.")
        return torch.sigmoid(self.network(features).squeeze(-1))


class QueryConditionedReconstructor(nn.Module):
    """Cross-attention reconstruction of class parts from query Patch tokens.

    Class prototypes provide the queries/residual content. Query Patch tokens
    provide keys and values. The output is ephemeral and never written back to
    persistent class memory.
    """

    def __init__(self, embed_dim=768):
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.query_projection = nn.Linear(self.embed_dim, self.embed_dim, bias=False)
        self.key_projection = nn.Linear(self.embed_dim, self.embed_dim, bias=False)
        self.value_projection = nn.Linear(self.embed_dim, self.embed_dim, bias=False)
        self.norm = nn.LayerNorm(self.embed_dim)

    def forward(self, query_patches, class_parts):
        if query_patches.ndim != 3:
            raise ValueError("query_patches must have shape [B,N,D].")
        if class_parts.ndim not in (3, 4):
            raise ValueError("class_parts must have shape [C,K,D] or [B,C,K,D].")
        batch, num_patches, dim = query_patches.shape
        if dim != self.embed_dim or class_parts.shape[-1] != self.embed_dim:
            raise ValueError("Query and prototype embedding dimensions must match.")
        if class_parts.ndim == 3:
            class_parts = class_parts.unsqueeze(0).expand(
                batch, -1, -1, -1
            )
        elif class_parts.shape[0] != batch:
            raise ValueError("Per-query class prototypes must match query batch size.")

        queries = self.query_projection(class_parts)
        keys = self.key_projection(query_patches)
        values = self.value_projection(query_patches)
        logits = torch.einsum("bckd,bnd->bckn", queries, keys)
        logits = logits / math.sqrt(self.embed_dim)
        attention = torch.softmax(logits, dim=-1)
        context = torch.einsum("bckn,bnd->bckd", attention, values)
        reconstructed = self.norm(queries + context)
        reconstructed = F.normalize(reconstructed, p=2, dim=-1)
        return reconstructed, attention


class GlobalLocalFusion(nn.Module):
    """Learn a single global/local mixture coefficient during base training."""

    def __init__(self, global_init=0.5, local_init=0.5):
        super().__init__()
        global_init = float(global_init)
        local_init = float(local_init)
        if global_init < 0 or local_init < 0 or global_init + local_init <= 0:
            raise ValueError("Initial global/local fusion weights are invalid.")
        alpha = global_init / (global_init + local_init)
        alpha = min(max(alpha, 1e-4), 1.0 - 1e-4)
        self.logit = nn.Parameter(torch.tensor(
            math.log(alpha / (1.0 - alpha)), dtype=torch.float32
        ))

    @property
    def alpha(self):
        return torch.sigmoid(self.logit)

    def forward(self, global_scores, local_scores):
        if global_scores.shape != local_scores.shape:
            raise ValueError("Global and local scores must have identical shapes.")
        alpha = self.alpha.to(dtype=global_scores.dtype)
        return alpha * global_scores + (1.0 - alpha) * local_scores


class VSMRViT(nn.Module):
    """Frozen ViT plus shared decomposition, learned gate and query reconstructor."""

    def __init__(self, args, encoder=None):
        super().__init__()
        if bool(getattr(args, "scratch", False)):
            raise ValueError(
                "VSMR requires the pretrained ImageNet-21K ViT-B/16; "
                "scratch backbone initialization is not supported."
            )
        self.backbone = FrozenViTBackbone(pretrained=True, encoder=encoder)
        dim = self.backbone.embed_dim
        self.decomposer = VisualSemanticDecomposer(
            embed_dim=dim,
            num_parts=int(getattr(args, "vsmr_num_parts", 6)),
            temperature=float(getattr(args, "vsmr_prompt_temperature", 1.0)),
        )
        self.reliability_gate = ReliabilityGate(
            embed_dim=dim,
            hidden_dim=int(getattr(args, "vsmr_gate_hidden_dim", max(128, dim // 2))),
        )
        self.reconstructor = QueryConditionedReconstructor(embed_dim=dim)
        self.fusion = GlobalLocalFusion(
            global_init=float(getattr(args, "vsmr_global_weight", 0.5)),
            local_init=float(getattr(args, "vsmr_local_weight_eval", 0.5)),
        )
        self._incremental_frozen = False

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        if self._incremental_frozen:
            self.decomposer.eval()
            self.reliability_gate.eval()
            self.reconstructor.eval()
            self.fusion.eval()
        return self

    def forward(self, images):
        cls_features, patch_features = self.backbone(images)
        global_features, parts, attention = self.decomposer(
            cls_features, patch_features
        )
        return {
            "global_features": global_features,
            "parts": parts,
            "attention": attention,
            "patch_features": patch_features,
        }

    def freeze_for_incremental(self):
        """Freeze every learned component before the first incremental session."""
        self._incremental_frozen = True
        self.decomposer.requires_grad_(False)
        self.reliability_gate.requires_grad_(False)
        self.reconstructor.requires_grad_(False)
        self.fusion.requires_grad_(False)
        self.eval()
