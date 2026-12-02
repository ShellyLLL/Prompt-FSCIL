import unittest

import torch
import torch.nn.functional as F

from models.base.continual_vsmr_calibration import (
    ChannelWisePrototypeCalibrator,
    empirical_bayes_channel_prior,
    prototype_moment_losses,
    weighted_token_moments,
)
from models.base.continual_vsmr_model import PromptGuidedVisualContext


def _synthetic_channel_tasks(seed=321, classes=80, tokens=16, dim=24):
    generator = torch.Generator().manual_seed(seed)
    coarse_centres = F.normalize(
        torch.randn(8, dim, generator=generator), dim=-1
    )
    group_ids = torch.arange(classes) % 8
    class_centres = F.normalize(
        coarse_centres[group_ids]
        + 0.35 * torch.randn(classes, dim, generator=generator),
        dim=-1,
    ) * 0.8

    support_clean = F.normalize(
        class_centres[:, None, :]
        + 0.18 * torch.randn(classes, tokens, dim, generator=generator),
        dim=-1,
    )
    reference = F.normalize(
        class_centres[:, None, :]
        + 0.18 * torch.randn(classes, tokens, dim, generator=generator),
        dim=-1,
    )

    true_scale = torch.ones(dim)
    true_scale[:6] = 0.60
    true_scale[6:12] = 1.35
    true_bias = torch.zeros(dim)
    true_bias[12:18] = 0.08
    true_bias[18:] = -0.07
    support = F.normalize(
        (support_clean - true_bias) / true_scale, dim=-1
    )

    query_generator = torch.Generator().manual_seed(seed + 1)
    query_patches = F.normalize(
        class_centres[:, None, None, :]
        + 0.70 * torch.randn(
            classes, 12, 24, dim, generator=query_generator
        ),
        dim=-1,
    )
    return class_centres, support, reference, query_patches


def _uniform_weights(batch, tokens):
    return torch.full((batch, tokens), 1.0 / tokens)


def _heldout_errors(support, reference, calibrated):
    weights_s = _uniform_weights(support.shape[0], support.shape[1])
    weights_r = _uniform_weights(reference.shape[0], reference.shape[1])
    mean_s, var_s = weighted_token_moments(support, weights_s)
    mean_r, var_r = weighted_token_moments(reference, weights_r)
    mean_c, var_c = weighted_token_moments(calibrated, weights_s)
    mean_error = F.mse_loss(mean_s, mean_r)
    calibrated_mean_error = F.mse_loss(mean_c, mean_r)
    variance_error = F.mse_loss(
        torch.log(var_s.clamp_min(1e-5)),
        torch.log(var_r.clamp_min(1e-5)),
    )
    calibrated_variance_error = F.mse_loss(
        torch.log(var_c.clamp_min(1e-5)),
        torch.log(var_r.clamp_min(1e-5)),
    )
    return (
        mean_error, calibrated_mean_error,
        variance_error, calibrated_variance_error,
    )


class TestBCMPCPrimitives(unittest.TestCase):
    def test_identity_initialization_and_unit_norm_output(self):
        torch.manual_seed(1)
        tokens = F.normalize(torch.randn(5, 16, 24), dim=-1)
        base_mean = torch.randn(24)
        calibrator = ChannelWisePrototypeCalibrator(embed_dim=24)
        calibrator.set_base_statistics(base_mean)
        output = calibrator(tokens)
        self.assertTrue(torch.allclose(output, tokens, atol=1e-6))
        self.assertTrue(torch.allclose(
            output.norm(dim=-1), torch.ones(5, 16), atol=1e-6
        ))

    def test_weighted_moments_are_token_permutation_invariant(self):
        torch.manual_seed(2)
        tokens = torch.randn(3, 16, 12)
        weights = torch.rand(3, 16) + 0.1
        permutation = torch.randperm(16)
        mean_a, var_a = weighted_token_moments(tokens, weights)
        mean_b, var_b = weighted_token_moments(
            tokens[:, permutation], weights[:, permutation]
        )
        self.assertTrue(torch.allclose(mean_a, mean_b, atol=1e-6))
        self.assertTrue(torch.allclose(var_a, var_b, atol=1e-6))

    def test_empirical_bayes_prior_uses_image_level_noise(self):
        torch.manual_seed(3)
        class_means = torch.randn(20, 6)
        within = torch.full((20, 6), 0.1)
        within[:, 0] = 8.0
        within[:, 1] = 4.0
        mean, shrinkage = empirical_bayes_channel_prior(
            class_means, within, shots=5
        )
        self.assertEqual(mean.shape, (6,))
        self.assertEqual(shrinkage.shape, (6,))
        self.assertTrue(torch.all(shrinkage > 0))
        self.assertTrue(torch.all(shrinkage <= 1))
        self.assertLess(float(shrinkage[0]), float(shrinkage[2]))
        self.assertLess(float(shrinkage[1]), float(shrinkage[2]))

    def test_rejects_missing_statistics_and_invalid_weights(self):
        calibrator = ChannelWisePrototypeCalibrator(embed_dim=8)
        with self.assertRaises(RuntimeError):
            calibrator(torch.randn(2, 16, 8))
        calibrator.set_base_statistics(torch.zeros(8))
        with self.assertRaises(ValueError):
            calibrator(torch.randn(2, 16, 7))
        with self.assertRaises(ValueError):
            weighted_token_moments(
                torch.randn(2, 16, 8), torch.zeros(2, 16)
            )

    def test_gradients_flow_through_frozen_vsmr_context_mapping(self):
        torch.manual_seed(4)
        dim, classes, tokens, patches = 24, 4, 16, 20
        context = PromptGuidedVisualContext(embed_dim=dim)
        for parameter in context.parameters():
            parameter.requires_grad_(False)
        calibrator = ChannelWisePrototypeCalibrator(embed_dim=dim)
        calibrator.set_base_statistics(torch.zeros(dim))

        support = F.normalize(torch.randn(classes, tokens, dim), dim=-1)
        weights = _uniform_weights(classes, tokens)
        calibrated = calibrator(support)
        class_features, _ = context.project_and_aggregate(calibrated, weights)

        query_patches = F.normalize(
            torch.randn(classes * 3, patches, dim), dim=-1
        )
        query_cls = torch.randn(classes * 3, dim)
        _, query_features, _ = context(query_cls, query_patches)
        labels = torch.arange(classes).repeat_interleave(3)
        loss = F.cross_entropy(query_features @ class_features.t() * 8.0, labels)
        loss.backward()

        self.assertIsNotNone(calibrator.raw_log_scale.grad)
        self.assertIsNotNone(calibrator.bias.grad)
        self.assertTrue(torch.isfinite(calibrator.raw_log_scale.grad).all())
        self.assertTrue(torch.isfinite(calibrator.bias.grad).all())
        self.assertTrue(any(
            float(gradient.abs().sum()) > 0
            for gradient in [
                calibrator.raw_log_scale.grad, calibrator.bias.grad
            ]
        ))
        self.assertTrue(all(
            parameter.grad is None for parameter in context.parameters()
        ))


class TestBCMPCSyntheticGeneralization(unittest.TestCase):
    def test_channel_calibration_reduces_heldout_class_moment_error(self):
        torch.manual_seed(5)
        _, support, reference, _ = _synthetic_channel_tasks()
        train_classes = 48
        dim = support.shape[-1]
        train_weights = _uniform_weights(train_classes, support.shape[1])
        ref_mean, _ = weighted_token_moments(
            reference[:train_classes], train_weights
        )
        base_mean = ref_mean.mean(dim=0)

        calibrator = ChannelWisePrototypeCalibrator(embed_dim=dim)
        calibrator.set_base_statistics(base_mean)
        optimizer = torch.optim.Adam(calibrator.parameters(), lr=0.025)

        for _ in range(800):
            calibrated_train = calibrator(support[:train_classes])
            mean_loss, variance_loss = prototype_moment_losses(
                calibrated_train,
                train_weights,
                reference[:train_classes],
                train_weights,
            )
            regularization = 0.005 * (
                calibrator.raw_log_scale.square().mean()
                + calibrator.bias.square().mean()
            )
            loss = mean_loss + 0.25 * variance_loss + regularization
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

        with torch.no_grad():
            calibrated_heldout = calibrator(support[train_classes:])
            errors = _heldout_errors(
                support[train_classes:],
                reference[train_classes:],
                calibrated_heldout,
            )

        raw_mean, calibrated_mean, raw_var, calibrated_var = errors
        self.assertLess(float(calibrated_mean), float(raw_mean) * 0.75)
        self.assertLess(float(calibrated_var), float(raw_var) * 0.75)
        self.assertTrue(torch.isfinite(calibrator.scale).all())
        self.assertTrue(torch.isfinite(calibrator.bias).all())


if __name__ == "__main__":
    unittest.main()
