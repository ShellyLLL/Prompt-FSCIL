"""Tests for the official OpenAI CLIP ViT-B/16 VSMR adapter."""
import sys
import types
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.base.continual_vsmr_model import ContinualVSMRViT
from models.base.continual_vsmr_trainer import ContinualVSMRFSCILTrainer
from models.base.vsmr_modules import FrozenViTBackbone


class DummyClipTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.resblocks = nn.ModuleList([nn.Identity() for _ in range(12)])

    def forward(self, x):
        for block in self.resblocks:
            x = block(x)
        return x


class DummyClipVisual(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 768, kernel_size=16, stride=16, bias=False)
        self.class_embedding = nn.Parameter(torch.randn(768) * 0.02)
        self.positional_embedding = nn.Parameter(torch.randn(197, 768) * 0.01)
        self.ln_pre = nn.LayerNorm(768)
        self.transformer = DummyClipTransformer()
        self.ln_post = nn.LayerNorm(768)
        self.proj = nn.Parameter(torch.randn(768, 512) * 0.02)
        self.input_resolution = 224


def fake_clip_module(visual):
    module = types.ModuleType("clip")
    module.load = Mock(return_value=(SimpleNamespace(visual=visual), None))
    return module


class TestOpenAIClipBackbone(unittest.TestCase):
    def test_loads_official_vit_b16_and_returns_preprojection_tokens(self):
        visual = DummyClipVisual()
        clip_module = fake_clip_module(visual)
        with patch.dict(sys.modules, {"clip": clip_module}):
            backbone = FrozenViTBackbone(
                pretrained=True,
                pretrained_weights="openai_clip",
                download_root="/tmp/openai-clip-cache",
            )

        clip_module.load.assert_called_once_with(
            "ViT-B/16", device="cpu", jit=False,
            download_root="/tmp/openai-clip-cache",
        )
        self.assertEqual(backbone.architecture, "OpenAI-CLIP-ViT-B/16")
        self.assertEqual(backbone.embed_dim, 768)
        self.assertEqual(backbone.input_size, 224)
        self.assertEqual(backbone.input_mean, (
            0.48145466, 0.4578275, 0.40821073,
        ))
        self.assertEqual(backbone.input_std, (
            0.26862954, 0.26130258, 0.27577711,
        ))
        self.assertEqual(backbone.input_interpolation, "bicubic")
        self.assertEqual(backbone.input_crop_pct, 1.0)
        self.assertFalse(any(parameter.requires_grad for parameter in backbone.parameters()))

        images = torch.randn(2, 3, 224, 224)
        cls, patches = backbone(images)
        self.assertEqual(cls.shape, (2, 768))
        self.assertEqual(patches.shape, (2, 196, 768))
        self.assertTrue(torch.allclose(cls.norm(dim=-1), torch.ones(2), atol=1e-5))
        self.assertTrue(torch.allclose(
            patches.norm(dim=-1), torch.ones(2, 196), atol=1e-5
        ))
        # The returned CLS remains the 768-D pre-projection representation.
        self.assertEqual(cls.shape[-1], visual.proj.shape[0])
        self.assertEqual(visual.proj.shape[-1], 512)

        backbone.train()
        self.assertFalse(backbone.encoder.training)

    def test_injected_clip_visual_is_used_without_import_or_download(self):
        visual = DummyClipVisual()
        backbone = FrozenViTBackbone(
            pretrained=True, encoder=visual, pretrained_weights="openai_clip"
        )
        self.assertIs(backbone.encoder, visual)
        with torch.no_grad():
            cls, patches = backbone(torch.randn(1, 3, 224, 224))
        self.assertEqual(cls.shape, (1, 768))
        self.assertEqual(patches.shape, (1, 196, 768))

    def test_rejects_wrong_resolution_and_non_vit_b16_visual(self):
        backbone = FrozenViTBackbone(
            pretrained=True, encoder=DummyClipVisual(), pretrained_weights="openai_clip"
        )
        with self.assertRaisesRegex(ValueError, "224x224"):
            backbone(torch.randn(1, 3, 112, 112))

        visual = DummyClipVisual()
        visual.proj = nn.Parameter(torch.randn(768, 256))
        with self.assertRaisesRegex(RuntimeError, "OpenAI CLIP ViT-B/16"):
            FrozenViTBackbone(
                pretrained=True, encoder=visual, pretrained_weights="openai_clip"
            )

    def test_model_incremental_contract_still_trains_only_shared_prompt(self):
        args = SimpleNamespace(
            scratch=False,
            continual_backbone="openai_clip",
            continual_clip_download_root=None,
            vsmr_prompt_temperature=1.0,
            continual_global_init=0.5,
        )
        model = ContinualVSMRViT(args, encoder=DummyClipVisual())
        self.assertEqual(
            model.architecture_id, "ContinualVSMR-OpenAI-CLIP-ViT-B16-V1.0"
        )
        model.freeze_for_incremental()
        trainable = [
            name for name, parameter in model.named_parameters()
            if parameter.requires_grad
        ]
        self.assertEqual(trainable, ["context.shared_prompt"])
        self.assertFalse(any(
            parameter.requires_grad for parameter in model.backbone.parameters()
        ))

    def test_eval_transform_matches_openai_clip_resize_crop_and_normalization(self):
        backbone = FrozenViTBackbone(
            pretrained=True, encoder=DummyClipVisual(), pretrained_weights="openai_clip"
        )
        trainer = ContinualVSMRFSCILTrainer.__new__(ContinualVSMRFSCILTrainer)
        trainer.model = SimpleNamespace(backbone=backbone)
        trainer.args = SimpleNamespace(dataset="cub200")
        trainer.use_scratch_resnet = False
        transform = trainer._eval_transform()
        steps = transform.transforms
        self.assertEqual(steps[1].size, 224)
        self.assertEqual(steps[1].interpolation, __import__(
            "torchvision"
        ).transforms.InterpolationMode.BICUBIC)
        self.assertEqual(steps[2].size, (224, 224))
        self.assertEqual(tuple(steps[-1].mean), backbone.input_mean)
        self.assertEqual(tuple(steps[-1].std), backbone.input_std)


if __name__ == "__main__":
    unittest.main()
