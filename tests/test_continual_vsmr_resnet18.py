from types import SimpleNamespace
import os
import tempfile
import unittest
from unittest.mock import patch

import torch
from torchvision.models import resnet18

from models.base.continual_vsmr_backbones import FrozenResNet18Backbone
from models.base.continual_vsmr_model import ContinualVSMR
from models.base.continual_vsmr_trainer import ContinualVSMRFSCILTrainer
from test_continual_vsmr import DummyViTEncoder
from test_continual_vsmr_calibration_training import make_trainer
from PIL import Image
from torchvision import transforms
import numpy as np


class TestFrozenResNet18Backbone(unittest.TestCase):
    def test_native_resolution_shapes_and_frozen_parameters(self):
        expected = {"cifar100": (32, 16), "mini_imagenet": (84, 121),
                    "cub200": (224, 49)}
        torch.manual_seed(2)
        for dataset, (size, token_count) in expected.items():
            with self.subTest(dataset=dataset):
                backbone = FrozenResNet18Backbone(dataset, encoder=resnet18(weights=None))
                global_features, local_features = backbone(torch.randn(2, 3, size, size))
                self.assertEqual(global_features.shape, (2, 512))
                self.assertEqual(local_features.shape, (2, token_count, 512))
                self.assertTrue(torch.allclose(global_features.norm(dim=-1), torch.ones(2), atol=1e-5))
                self.assertTrue(torch.allclose(local_features.norm(dim=-1),
                                               torch.ones(2, token_count), atol=1e-5))
                self.assertTrue(all(not p.requires_grad for p in backbone.parameters()))
                backbone.train()
                self.assertFalse(backbone.encoder.training)
                self.assertTrue(all(not m.training for m in backbone.modules()
                                    if isinstance(m, torch.nn.BatchNorm2d)))

    def test_wrong_native_input_resolution_is_rejected(self):
        backbone = FrozenResNet18Backbone("cifar100", encoder=resnet18(weights=None))
        with self.assertRaisesRegex(ValueError, "32x32"):
            backbone(torch.randn(1, 3, 84, 84))

    def test_cli_requests_imagenet_weights_or_strict_local_checkpoint(self):
        encoder = resnet18(weights=None)
        with patch("models.base.continual_vsmr_backbones.resnet18",
                   return_value=encoder) as create:
            backbone = FrozenResNet18Backbone("cub200")
            self.assertEqual(create.call_args.kwargs["weights"].name, "IMAGENET1K_V1")
            self.assertEqual(backbone.pretraining, "ImageNet-1K")

    def test_model_and_trainer_keep_legacy_vit_default_but_cli_resnet_default(self):
        args = SimpleNamespace(scratch=False, dataset="mini_imagenet",
                               vsmr_prompt_temperature=1.0, continual_global_init=0.5,
                               continual_backbone="resnet18")
        model = ContinualVSMR(args, encoder=resnet18(weights=None))
        self.assertEqual(model.context.embed_dim, 512)
        self.assertEqual(model.backbone.embed_dim, 512)
        legacy_args = SimpleNamespace(scratch=False, vsmr_prompt_temperature=1.0,
                                      continual_global_init=0.5)
        legacy_model = ContinualVSMR(legacy_args, encoder=DummyViTEncoder())
        self.assertEqual(legacy_model.backbone.embed_dim, 8)
        import importlib.util
        from pathlib import Path
        spec = importlib.util.spec_from_file_location(
            "fscil_train_cli", Path(__file__).resolve().parents[1] / "train.py")
        cli = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cli)
        parsed = cli.get_command_line_parser().parse_args([])
        self.assertEqual(parsed.continual_backbone, "resnet18")

    def test_local_checkpoint_loads_strictly(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "backbone.pth")
            encoder = resnet18(weights=None)
            expected_kernel = encoder.conv1.weight.detach().clone()
            torch.save(encoder.state_dict(), path)
            loaded = FrozenResNet18Backbone("cifar100", checkpoint=path)
            self.assertEqual(loaded.pretraining, "local_checkpoint")
            self.assertTrue(torch.equal(expected_kernel, loaded.encoder.conv1.weight))
            bad = encoder.state_dict()
            bad.pop(next(iter(bad)))
            torch.save(bad, path)
            with self.assertRaises(RuntimeError):
                FrozenResNet18Backbone("cifar100", checkpoint=path)

    def test_batchnorm_and_weights_stay_fixed_during_prompt_backward(self):
        args = SimpleNamespace(continual_backbone="resnet18", dataset="cifar100")
        model = ContinualVSMR(args, encoder=resnet18(weights=None))
        model.freeze_for_incremental()
        before = {k: v.clone() for k, v in model.backbone.state_dict().items()}
        model.train()
        output = model(torch.randn(2, 3, 32, 32, requires_grad=True))
        output["context_features"].square().sum(dim=-1).mean().backward()
        self.assertIsNotNone(model.context.shared_prompt.grad)
        self.assertTrue(all(p.grad is None for p in model.backbone.parameters()))
        for key, value in before.items():
            self.assertTrue(torch.equal(value, model.backbone.state_dict()[key]), key)


class ImageDataset:
    def __init__(self, labels, size):
        self.targets = labels
        self.size = size
        self.transform = transforms.ToTensor()

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, index):
        image = np.random.RandomState(index + 17).randint(
            0, 256, (self.size, self.size, 3), dtype=np.uint8)
        return self.transform(Image.fromarray(image)), self.targets[index]


class TestResNet18Pipeline(unittest.TestCase):
    @staticmethod
    def trainer(directory, dataset):
        trainer = make_trainer(directory)
        trainer.args.continual_backbone = "resnet18"
        trainer.args.dataset = dataset
        trainer.args.num_workers = 0
        trainer.args.continual_eval_batch_size = 8
        trainer.model = ContinualVSMR(trainer.args, encoder=resnet18(weights=None))
        # Use actual image preprocessing, real ResNet spatial features and caches.
        del trainer._extract
        return trainer

    def test_full_image_pipeline_all_resolutions_and_checkpoint_restore(self):
        sizes = {"cifar100": (32, 16), "mini_imagenet": (84, 121), "cub200": (224, 49)}
        for dataset, (size, local_count) in sizes.items():
            with self.subTest(dataset=dataset), tempfile.TemporaryDirectory() as directory:
                torch.manual_seed(21)
                trainer = self.trainer(directory, dataset)
                base = ImageDataset([c for c in range(4) for _ in range(6)], size)
                original_transform = base.transform
                cache = trainer._extract(base)
                self.assertEqual(cache["patches"].shape, (24, local_count, 512))
                self.assertEqual(cache["cls"].shape, (24, 512))
                self.assertIs(base.transform, original_transform)
                trainer._train_base(base)
                self.assertEqual(trainer.calibrator.embed_dim, 512)
                old_tokens = trainer.memory.state_dict()["features"].clone()
                old_birth = {k: v.clone() for k, v in trainer.birth_prototypes.items()}
                backbone_before = {k: v.clone() for k, v in trainer.model.backbone.state_dict().items()}
                trainer._incremental_session(ImageDataset([4, 4], size), 1)
                self.assertTrue(torch.equal(old_tokens, trainer.memory.state_dict()["features"][:4]))
                for key, value in old_birth.items():
                    self.assertTrue(torch.equal(value, trainer.birth_prototypes[key]))
                for key, value in backbone_before.items():
                    self.assertTrue(torch.equal(value, trainer.model.backbone.state_dict()[key]), key)
                self.assertTrue(all(p.grad is None for p in trainer.calibrator.parameters()))
                metrics = trainer._evaluate(ImageDataset(list(range(5)), size), 1)
                self.assertEqual(metrics["backbone"]["input_size"], size)
                path = os.path.join(directory, "continual_vsmr_S1.pth")
                restored = self.trainer(directory, dataset)
                self.assertEqual(restored.load_checkpoint(path), 1)
                self.assertTrue(torch.allclose(trainer.calibrator.scale, restored.calibrator.scale))
                restored.model.assert_incremental_parameter_contract()

    def test_checkpoint_rejects_different_resolution_and_legacy_vit(self):
        with tempfile.TemporaryDirectory() as directory:
            trainer = self.trainer(directory, "cifar100")
            # Isolate the early checkpoint contract from the rest of the state.
            from models.base.continual_vsmr_backbones import backbone_signature
            path = os.path.join(directory, "mismatch.pth")
            state = {"architecture": "ContinualVSMR-Prompt-V1.0",
                     "backbone": backbone_signature(trainer.model.backbone)}
            torch.save(state, path)
            with self.assertRaisesRegex(RuntimeError, "backbone/preprocessing"):
                self.trainer(directory, "mini_imagenet").load_checkpoint(path)
            state.pop("backbone")
            torch.save(state, path)
            with self.assertRaisesRegex(RuntimeError, "Legacy ViT"):
                trainer.load_checkpoint(path)

    def test_preprocessing_is_identical_across_extraction_and_evaluation(self):
        with tempfile.TemporaryDirectory() as directory:
            for dataset, size in (("cifar100", 32), ("mini_imagenet", 84), ("cub200", 224)):
                trainer = self.trainer(directory, dataset)
                transform = trainer._eval_transform()
                image = Image.new("RGB", (size + 10, size + 20), (12, 34, 56))
                result = transform(image)
                self.assertEqual(result.shape, (3, size, size))
                expected = (torch.tensor([12, 34, 56]) / 255 - torch.tensor([0.485, 0.456, 0.406])) / torch.tensor([0.229, 0.224, 0.225])
                self.assertTrue(torch.allclose(result[:, size // 2, size // 2], expected))


if __name__ == "__main__":
    unittest.main()
