import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.base.continual_vsmr import (
    ClassPrototypeMemory, spherical_kmeans, pairwise_cosine_matrix,
    prototype_position_loss, prototype_relation_loss,
)
from models.base.continual_vsmr_model import (
    ContinualVSMRViT, PromptGuidedVisualContext,
)
from models.base.continual_vsmr_trainer import ContinualVSMRFSCILTrainer
from models.base.vsmr_modules import FrozenViTBackbone


class DummyPatchEmbed(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.patch_size = (16, 16)
        self.projection = nn.Linear(3, dim)

    def forward(self, images):
        pooled = F.adaptive_avg_pool2d(images, (2, 2)).flatten(2).transpose(1, 2)
        return self.projection(pooled)


class DummyViTEncoder(nn.Module):
    def __init__(self, dim=8, num_blocks=2):
        super().__init__()
        self.num_features = dim
        self.patch_embed = DummyPatchEmbed(dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, 5, dim))
        self.pos_drop = nn.Identity()
        self.blocks = nn.ModuleList([
            nn.Linear(dim, dim) for _ in range(num_blocks)
        ])
        self.norm = nn.LayerNorm(dim)
        self.default_cfg = {
            "mean": (0.5, 0.5, 0.5), "std": (0.5, 0.5, 0.5),
            "interpolation": "bicubic", "crop_pct": 0.9,
        }

    def _pos_embed(self, patches):
        tokens = torch.cat([
            self.cls_token.expand(patches.shape[0], -1, -1), patches
        ], dim=1)
        return self.pos_drop(tokens + self.pos_embed)


class TestFrozenViTBackboneWeights(unittest.TestCase):
    def _encoder(self):
        return DummyViTEncoder(dim=768, num_blocks=12)

    def _factory_kwargs(self):
        return {
            "pretrained": True,
            "num_classes": 0,
            "global_pool": "token",
            "drop_rate": 0.0,
            "attn_drop_rate": 0.0,
            "drop_path_rate": 0.0,
        }

    def test_backbone_is_fixed_to_imagenet21k_weights(self):
        encoder = self._encoder()
        with patch(
            "models.base.vsmr_modules.model_My.vit_base_patch16_224"
        ) as imagenet1k, patch(
            "models.base.vsmr_modules.model_My.vit_base_patch16_224_in21k",
            return_value=encoder,
        ) as imagenet21k:
            backbone = FrozenViTBackbone(pretrained=True)

        imagenet21k.assert_called_once_with(**self._factory_kwargs())
        imagenet1k.assert_not_called()
        self.assertEqual(backbone.pretrained_weights, "imagenet21k")
        self.assertFalse(any(p.requires_grad for p in backbone.parameters()))



class TestContinualVSMRCLI(unittest.TestCase):
    def test_cli_defaults_to_the_only_supported_architecture_and_fixed_backbone(self):
        from train import get_command_line_parser

        parser = get_command_line_parser()
        args = parser.parse_args([])
        options = {
            option
            for action in parser._actions
            for option in action.option_strings
        }
        self.assertEqual(args.method, "continual_vsmr")
        self.assertNotIn("--continual_vit_weights", options)
        self.assertNotIn("--continual_num_prototype_tokens", options)
        self.assertNotIn("-scratch", options)
        self.assertNotIn("-vit", options)
        self.assertNotIn("-clip", options)


class TestSphericalKMeans(unittest.TestCase):
    def test_centres_are_normalized_weights_sum_and_repeatable(self):
        torch.manual_seed(4)
        features = torch.randn(80, 8)
        a, wa = spherical_kmeans(features, 16, iterations=8, seed=3)
        b, wb = spherical_kmeans(features, 16, iterations=8, seed=3)
        self.assertEqual(a.shape, (16, 8))
        self.assertEqual(wa.shape, (16,))
        self.assertTrue(torch.allclose(a.norm(dim=-1), torch.ones(16), atol=1e-5))
        self.assertTrue(torch.all(wa > 0))
        self.assertAlmostEqual(float(wa.sum()), 1.0, places=6)
        self.assertTrue(torch.equal(a, b))
        self.assertTrue(torch.equal(wa, wb))

    def test_rejects_too_few_tokens_and_nonfinite(self):
        with self.assertRaises(ValueError):
            spherical_kmeans(torch.randn(3, 4), 4)
        x = torch.randn(8, 4)
        x[0, 0] = float("nan")
        with self.assertRaises(ValueError):
            spherical_kmeans(x, 4)


class TestClassPrototypeMemory(unittest.TestCase):
    def test_only_class_level_tokens_are_persisted(self):
        memory = ClassPrototypeMemory(16)
        tokens = F.normalize(torch.randn(16, 8), dim=-1)
        weights = torch.ones(16) / 16
        memory.add_class(0, tokens, weights)
        memory.add_class(1, tokens + 0.1, weights)
        state = memory.state_dict()
        self.assertEqual(state["features"].shape, (2, 16, 8))
        self.assertEqual(state["weights"].shape, (2, 16))
        self.assertEqual(state["class_ids"], [0, 1])
        self.assertEqual(memory.memory_bytes(), state["features"].numel() * 2
                         + state["weights"].numel() * 2)
        restored = ClassPrototypeMemory(16)
        restored.load_state_dict(state)
        f, w, c = restored.tensors("cpu")
        self.assertEqual(f.shape, (2, 16, 8))
        self.assertEqual(w.shape, (2, 16))
        self.assertEqual(c.tolist(), [0, 1])

    def test_rejects_duplicate_class_or_invalid_weights(self):
        memory = ClassPrototypeMemory(2)
        tokens = torch.randn(2, 4)
        weights = torch.tensor([0.5, 0.5])
        memory.add_class(0, tokens, weights)
        with self.assertRaises(RuntimeError):
            memory.add_class(0, tokens, weights)
        with self.assertRaises(ValueError):
            memory.add_class(1, tokens, torch.tensor([1.0, 0.0]))


class TestVSMRMappingAndLosses(unittest.TestCase):
    def test_image_and_class_tokens_share_same_mapping(self):
        torch.manual_seed(2)
        context = PromptGuidedVisualContext(embed_dim=8)
        image_tokens = torch.randn(3, 5, 8)
        class_tokens = torch.randn(3, 16, 8)
        image_features, _ = context.project_and_aggregate(image_tokens)
        class_features, _ = context.project_and_aggregate(
            class_tokens, torch.ones(3, 16) / 16
        )
        self.assertEqual(image_features.shape, (3, 8))
        self.assertEqual(class_features.shape, (3, 8))
        self.assertTrue(torch.allclose(image_features.norm(dim=-1), torch.ones(3)))
        self.assertTrue(torch.allclose(class_features.norm(dim=-1), torch.ones(3)))

    def test_position_and_relation_losses_have_gradients(self):
        reference = F.normalize(torch.randn(4, 8), dim=-1)
        current = (reference + 0.05 * torch.randn_like(reference)).requires_grad_()
        position = prototype_position_loss(current, reference)
        relations = pairwise_cosine_matrix(current)
        reference_relations = pairwise_cosine_matrix(reference)
        relation = prototype_relation_loss(relations, reference_relations)
        total = position + relation
        total.backward()
        self.assertTrue(torch.isfinite(current.grad).all())
        self.assertGreater(float(total.detach()), 0.0)

    def test_relation_loss_handles_single_historical_class(self):
        current = torch.ones(1, 1)
        reference = torch.ones(1, 1)
        loss = prototype_relation_loss(current, reference)
        self.assertEqual(float(loss), 0.0)

    def test_incremental_only_shared_prompt_trainable(self):
        model = ContinualVSMRViT(
            SimpleNamespace(vsmr_prompt_temperature=1.0,
                            continual_global_init=0.5),
            encoder=DummyViTEncoder(),
        )
        model.freeze_for_incremental()
        trainable = [name for name, p in model.named_parameters() if p.requires_grad]
        self.assertEqual(trainable, ["context.shared_prompt"])
        tokens = torch.randn(2, 5, 8)
        _, context_features, _ = model.context(
            torch.randn(2, 8), tokens
        )
        context_features.sum().backward()
        self.assertIsNotNone(model.context.shared_prompt.grad)
        for name, parameter in model.named_parameters():
            if name != "context.shared_prompt":
                self.assertIsNone(parameter.grad, name)


class SyntheticFeatureDataset:
    def __init__(self, labels, seed):
        self.targets = list(labels)
        generator = torch.Generator().manual_seed(seed)
        count = len(labels)
        self.cache = {
            "cls": torch.randn(count, 8, generator=generator),
            "patches": torch.randn(count, 4, 8, generator=generator),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


class TestSyntheticBaseIncrementalArchitecture(unittest.TestCase):
    def test_class_memory_base_to_incremental_without_sample_replay(self):
        torch.manual_seed(11)
        args = SimpleNamespace(
            vsmr_prompt_temperature=1.0, continual_global_init=0.5,
            base_class=2, way=1, shot=4, epochs_base=1, epochs_new=1,
            continual_kmeans_iterations=3,
            continual_feature_batch_size=4, continual_prompt_lr=1e-3,
            continual_prompt_weight_decay=0.0, vsmr_lr=1e-3,
            vsmr_weight_decay=0.0, continual_history_position_weight=0.1,
            continual_history_relation_weight=0.1, vsmr_logit_scale=4.0,
        )
        trainer = ContinualVSMRFSCILTrainer.__new__(ContinualVSMRFSCILTrainer)
        trainer.args = args
        trainer.device = torch.device("cpu")
        trainer.seed = 11
        trainer.num_tokens = 16
        trainer.kmeans_iterations = 3
        trainer.logit_scale = 4.0
        trainer.model = ContinualVSMRViT(args, encoder=DummyViTEncoder())
        trainer.memory = ClassPrototypeMemory(16)
        trainer.global_prototypes = {}
        trainer.birth_prototypes = {}
        trainer.reference_relations = None
        trainer.reference_relation_classes = []
        trainer.classes = []
        trainer.session_records = []
        trainer.confusion_matrices = {}
        trainer.timings = {}
        trainer.save_dir = None
        trainer._log = lambda record: None
        trainer._extract = lambda dataset, batch_size=None: dataset.cache

        import tempfile
        with tempfile.TemporaryDirectory() as directory:
            trainer.save_dir = directory
            base = SyntheticFeatureDataset([0] * 4 + [1] * 4, seed=12)
            trainer._train_base(base)
            self.assertEqual(trainer.classes, [0, 1])
            self.assertEqual(len(trainer.memory), 2)
            memory_features, memory_weights, memory_classes = trainer.memory.tensors("cpu")
            self.assertEqual(memory_features.shape, (2, 16, 8))
            self.assertEqual(memory_weights.shape, (2, 16))
            self.assertEqual(memory_classes.tolist(), [0, 1])
            self.assertEqual(set(trainer.birth_prototypes), {0, 1})
            self.assertEqual(trainer.reference_relation_classes, [0, 1])
            self.assertFalse(hasattr(trainer, "sample_birth"))
            self.assertFalse(hasattr(trainer, "feature_memory"))

            old_birth = {k: v.clone() for k, v in trainer.birth_prototypes.items()}
            support = SyntheticFeatureDataset([2] * 4, seed=13)
            trainer._incremental_session(support, 1)
            self.assertEqual(trainer.classes, [0, 1, 2])
            self.assertEqual(len(trainer.memory), 3)
            self.assertEqual(trainer.reference_relation_classes, [0, 1, 2])
            self.assertEqual(set(trainer.birth_prototypes), {0, 1, 2})
            for class_id in [0, 1]:
                self.assertTrue(torch.equal(trainer.birth_prototypes[class_id], old_birth[class_id]))
            trainable = [
                name for name, parameter in trainer.model.named_parameters()
                if parameter.requires_grad
            ]
            self.assertEqual(trainable, ["context.shared_prompt"])
            checkpoint = torch.load(
                directory + "/continual_vsmr_S1.pth",
                map_location="cpu", weights_only=False,
            )
            self.assertEqual(checkpoint["architecture"], "ContinualVSMR-Prompt-V1.0")
            self.assertEqual(checkpoint["backbone_pretrained_weights"], "imagenet21k")
            self.assertEqual(checkpoint["class_prototype_memory"]["features"].shape, (3, 16, 8))
            self.assertNotIn("feature_memory", checkpoint)

            restored = ContinualVSMRFSCILTrainer.__new__(ContinualVSMRFSCILTrainer)
            restored.device = torch.device("cpu")
            restored.model = ContinualVSMRViT(args, encoder=DummyViTEncoder())
            restored.memory = ClassPrototypeMemory(16)
            restored.load_checkpoint(directory + "/continual_vsmr_S1.pth")
            self.assertEqual(restored.classes, [0, 1, 2])
            self.assertEqual(restored.memory.class_ids, [0, 1, 2])
            self.assertEqual(restored.reference_relation_classes, [0, 1, 2])

            wrong_backbone_path = directory + "/wrong_backbone.pth"
            wrong_backbone = torch.load(
                directory + "/continual_vsmr_S1.pth",
                map_location="cpu", weights_only=False,
            )
            wrong_backbone["backbone_pretrained_weights"] = "imagenet1k"
            torch.save(wrong_backbone, wrong_backbone_path)
            with self.assertRaisesRegex(RuntimeError, "ImageNet-21K"):
                restored.load_checkpoint(wrong_backbone_path)


if __name__ == "__main__":
    unittest.main()
