"""Scratch-initialized CNN backbones for Continual VSMR.

CIFAR-100 uses the repository's CIFAR ResNet-20 at native 32x32 resolution.
MiniImageNet and CUB-200 use ResNet-18 at 84x84 and 224x224 respectively.
No external checkpoint is loaded. The backbone is trained on Base classes,
then frozen before VSMR adaptation and every Incremental session.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.resnet18_encoder import resnet18
from models.resnet20_cifar import resnet20
from .continual_vsmr_model import PromptGuidedVisualContext, GlobalContextFusion


class ScratchResNetBackbone(nn.Module):
    """Return normalized global and spatial features from a random-init CNN."""

    def __init__(self, dataset):
        super().__init__()
        self.dataset = str(dataset)
        if self.dataset == "cifar100":
            self.encoder = resnet20()
            self.architecture = "ResNet20-CIFAR"
            self.embed_dim = 64
            self.input_size = 32
            self.input_mean = (0.507, 0.487, 0.441)
            self.input_std = (0.267, 0.256, 0.276)
        elif self.dataset == "mini_imagenet":
            self.encoder = resnet18(pretrained=False)
            self.architecture = "ResNet18"
            self.embed_dim = 512
            self.input_size = 84
            self.input_mean = (0.485, 0.456, 0.406)
            self.input_std = (0.229, 0.224, 0.225)
        elif self.dataset == "cub200":
            self.encoder = resnet18(pretrained=False)
            self.architecture = "ResNet18"
            self.embed_dim = 512
            self.input_size = 224
            self.input_mean = (0.485, 0.456, 0.406)
            self.input_std = (0.229, 0.224, 0.225)
        else:
            raise ValueError(
                "Scratch ResNet VSMR supports cifar100, mini_imagenet, and cub200; "
                "got {!r}.".format(self.dataset)
            )
        self.pretrained_weights = "scratch"
        self.input_interpolation = "bilinear"
        self.input_crop_pct = 1.0

    def extract_map(self, images):
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError("Expected RGB images [B,3,H,W].")
        if tuple(images.shape[-2:]) != (self.input_size, self.input_size):
            raise ValueError(
                "{} expects {}x{} input, got {}x{}.".format(
                    self.architecture, self.input_size, self.input_size,
                    images.shape[-2], images.shape[-1],
                )
            )
        feature_map = self.encoder(images)
        if feature_map.ndim != 4 or feature_map.shape[1] != self.embed_dim:
            raise RuntimeError(
                "Unexpected {} feature map shape: {}.".format(
                    self.architecture, tuple(feature_map.shape)
                )
            )
        return feature_map

    def forward(self, images):
        feature_map = self.extract_map(images)
        global_features = F.adaptive_avg_pool2d(feature_map, 1).flatten(1)
        global_features = F.normalize(global_features, p=2, dim=-1)
        spatial_tokens = feature_map.flatten(2).transpose(1, 2)
        spatial_tokens = F.normalize(spatial_tokens, p=2, dim=-1)
        return global_features, spatial_tokens


class ContinualVSMRResNet(nn.Module):
    """Scratch ResNet + shared Prompt + Global-Context class prototypes."""

    architecture_id = "ContinualVSMR-ResNet-Scratch-V1.0"

    def __init__(self, args):
        super().__init__()
        self.backbone = ScratchResNetBackbone(args.dataset)
        self.context = PromptGuidedVisualContext(
            embed_dim=self.backbone.embed_dim,
            temperature=float(getattr(args, "vsmr_prompt_temperature", 1.0)),
        )
        self.fusion = GlobalContextFusion(
            global_init=float(getattr(args, "continual_global_init", 0.5))
        )
        self._incremental_prompt_only = False

    def train(self, mode=True):
        super().train(mode)
        # Base backbone training is performed explicitly by the trainer through
        # backbone.encoder.train(); all VSMR adaptation runs keep BN statistics fixed.
        self.backbone.eval()
        if self._incremental_prompt_only:
            self.context.eval()
            self.fusion.eval()
        return self

    def forward_features(self, global_features, spatial_tokens):
        global_features, context_features, attention = self.context(
            global_features, spatial_tokens
        )
        return {
            "global_features": global_features,
            "context_features": context_features,
            "attention": attention,
        }

    def forward(self, images):
        global_features, spatial_tokens = self.backbone(images)
        output = self.forward_features(global_features, spatial_tokens)
        output["cls_features"] = global_features
        output["patch_features"] = spatial_tokens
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
            name for name, parameter in self.named_parameters()
            if parameter.requires_grad
        ]
        if trainable != ["context.shared_prompt"]:
            raise RuntimeError(
                "Only context.shared_prompt may be trainable; got {}.".format(trainable)
            )
