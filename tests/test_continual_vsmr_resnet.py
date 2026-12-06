"""Tests for random-init ResNet backbones used by Continual VSMR."""
import unittest
from types import SimpleNamespace

import torch

from models.base.continual_vsmr_resnet_model import (
    ScratchResNetBackbone, ContinualVSMRResNet,
)


class TestScratchResNetBackbones(unittest.TestCase):
    def test_dataset_backbone_dimensions_and_spatial_tokens(self):
        cases = [
            ("cifar100", 32, 64, 64),
            ("mini_imagenet", 84, 512, 9),
            ("cub200", 224, 512, 49),
        ]
        for dataset, size, dim, tokens in cases:
            with self.subTest(dataset=dataset):
                backbone = ScratchResNetBackbone(dataset)
                self.assertEqual(backbone.pretrained_weights, "scratch")
                self.assertEqual(backbone.input_size, size)
                self.assertTrue(all(p.requires_grad for p in backbone.parameters()))
                backbone.eval()
                with torch.no_grad():
                    global_features, spatial = backbone(torch.randn(2, 3, size, size))
                self.assertEqual(global_features.shape, (2, dim))
                self.assertEqual(spatial.shape, (2, tokens, dim))
                self.assertTrue(torch.allclose(
                    global_features.norm(dim=-1), torch.ones(2), atol=1e-5
                ))

    def test_incremental_freezes_backbone_and_only_trains_shared_prompt(self):
        model = ContinualVSMRResNet(SimpleNamespace(
            dataset="cifar100", vsmr_prompt_temperature=1.0,
            continual_global_init=0.5,
        ))
        model.freeze_for_incremental()
        trainable = [name for name, p in model.named_parameters() if p.requires_grad]
        self.assertEqual(trainable, ["context.shared_prompt"])
        self.assertFalse(any(p.requires_grad for p in model.backbone.parameters()))

    def test_wrong_resolution_is_rejected(self):
        backbone = ScratchResNetBackbone("mini_imagenet")
        with self.assertRaisesRegex(ValueError, "expects 84x84"):
            backbone(torch.randn(1, 3, 224, 224))


if __name__ == "__main__":
    unittest.main()
