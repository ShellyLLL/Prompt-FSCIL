"""Frozen convolutional features for dataset-specific Continual VSMR inputs."""
import torch
from torch import nn
import torch.nn.functional as F
from torchvision.models import resnet18, ResNet18_Weights


class FrozenResNet18Backbone(nn.Module):
    """ImageNet-1K ResNet-18, pooled global vector and spatial local tokens.

    CIFAR and miniImageNet keep the pretrained 7x7 kernel, but use stride 1
    and no max-pool. Their final grids are 4x4 and 11x11 respectively.
    CUB uses the original stride-32 network with a 7x7 final grid.
    """

    def __init__(self, dataset, encoder=None, checkpoint=None):
        super().__init__()
        resolutions = {"cifar100": 32, "mini_imagenet": 84, "cub200": 224}
        if dataset not in resolutions:
            raise ValueError("ResNet-18 supports cifar100, mini_imagenet and cub200.")
        self.input_size = resolutions[dataset]
        self.embed_dim = 512
        self.name = "resnet18"
        self.dataset = dataset
        self.stem = ("imagenet" if dataset == "cub200"
                     else "stride1_no_maxpool")
        self.pretraining = "ImageNet-1K" if checkpoint is None else "local_checkpoint"
        if encoder is not None:
            self.pretraining = "injected_encoder"
        self.input_mean = (0.485, 0.456, 0.406)
        self.input_std = (0.229, 0.224, 0.225)
        self.input_interpolation = "bilinear"
        self.input_crop_pct = 1.0 if dataset == "cifar100" else 0.875
        if encoder is not None and checkpoint is not None:
            raise ValueError("Use either an injected encoder or a backbone checkpoint.")
        if encoder is None:
            encoder = resnet18(weights=None if checkpoint else ResNet18_Weights.IMAGENET1K_V1)
            if checkpoint:
                # Exact torchvision state dict, including fc; no partial/random loading.
                state = torch.load(checkpoint, map_location="cpu", weights_only=True)
                encoder.load_state_dict(state, strict=True)
        if encoder.fc.in_features != 512 or encoder.conv1.weight.shape != (64, 3, 7, 7):
            raise ValueError("Expected a standard torchvision ResNet-18 encoder.")
        self.encoder = encoder
        self.encoder.fc = nn.Identity()
        if dataset in ("cifar100", "mini_imagenet"):
            self.encoder.conv1.stride = (1, 1)
            self.encoder.maxpool = nn.Identity()
        self.requires_grad_(False)
        self.eval()

    def train(self, mode=True):
        # BatchNorm running statistics are part of the frozen representation.
        super().train(False)
        return self

    @torch.no_grad()
    def forward(self, images):
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError("Expected RGB images [B,3,H,W].")
        if tuple(images.shape[-2:]) != (self.input_size, self.input_size):
            raise ValueError("ResNet-18 {} requires {}x{} input.".format(
                self.dataset, self.input_size, self.input_size))
        encoder = self.encoder
        features = encoder.maxpool(encoder.relu(encoder.bn1(encoder.conv1(images))))
        for layer in (encoder.layer1, encoder.layer2, encoder.layer3, encoder.layer4):
            features = layer(features)
        global_features = F.normalize(features.mean(dim=(-2, -1)), dim=-1)
        local_features = F.normalize(features.flatten(2).transpose(1, 2), dim=-1)
        return global_features, local_features


def backbone_signature(backbone):
    """Persist preprocessing and architecture as part of the feature-space contract."""
    name = getattr(backbone, "name", "vit_b16")
    return {
        "name": name, "embed_dim": backbone.embed_dim,
        "input_size": getattr(backbone, "input_size", 224),
        "stem": getattr(backbone, "stem", "patch16"),
        "mean": list(backbone.input_mean), "std": list(backbone.input_std),
        "interpolation": backbone.input_interpolation,
        "crop_pct": backbone.input_crop_pct,
    }
