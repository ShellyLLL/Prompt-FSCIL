import unittest
from types import SimpleNamespace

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


class DummyPatchEmbed(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.patch_size = (16, 16)
        self.projection = nn.Linear(3, dim)

    def forward(self, images):
        pooled = F.adaptive_avg_pool2d(images, (2, 2)).flatten(2).transpose(1, 2)
        return self.projection(pooled)


class DummyViTEncoder(nn.Module):
    def __init__(self, dim=8):
        super().__init__()
        self.num_features = dim
        self.patch_embed = DummyPatchEmbed(dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, 5, dim))
        self.pos_drop = nn.Identity()
        self.blocks = nn.ModuleList([nn.Linear(dim, dim), nn.Linear(dim, dim)])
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
            SimpleNamespace(scratch=False, vsmr_prompt_temperature=1.0,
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


if __name__ == "__main__":
    unittest.main()
