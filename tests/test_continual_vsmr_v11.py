"""V1.1 regression tests: configuration, statistics, caching and migration."""
import os
import tempfile
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F

from models.base.continual_vsmr import ClassPrototypeMemory, spherical_kmeans
from models.base.continual_vsmr_calibration import (
    ChannelWisePrototypeCalibrator, empirical_bayes_channel_prior,
    prototype_moment_losses, stabilized_log_variance, weighted_token_moments,
)
from models.base import continual_vsmr_calibration_training as ct
from test_continual_vsmr_calibration_training import config, base_data, support_data, make_trainer


class TestV11Configuration(unittest.TestCase):
    def test_cli_defaults_and_auto_way(self):
        from train import get_command_line_parser
        parser = get_command_line_parser()
        args = parser.parse_args([])
        self.assertFalse(args.continual_calibration)
        self.assertEqual(args.continual_num_tokens, 2)
        self.assertEqual((args.epochs_base, args.epochs_new, args.seed), (50, 20, 1))
        self.assertEqual((args.continual_feature_batch_size, args.continual_eval_batch_size), (128, 128))
        self.assertEqual((args.continual_history_position_weight, args.continual_history_relation_weight),
                         (0.1, 0.1))
        args.way, args.shot = 10, 5
        cfg = ct.CalibrationConfig.from_args(args)
        self.assertEqual((cfg.prior, cfg.variance_mode, cfg.variance_eps, cfg.way),
                         ("eb", "additive", 1e-5, 10))
        self.assertEqual((cfg.shots, cfg.reference_shots, cfg.query_shots), (5, 10, 15))
        self.assertEqual((cfg.mean_weight, cfg.variance_weight, cfg.query_weight, cfg.prior_weight),
                         (1.0, 0.1, 1.0, 0.001))
        self.assertEqual(ct.CalibrationConfig().query_shots, cfg.query_shots)
        self.assertEqual(ClassPrototypeMemory().num_tokens, args.continual_num_tokens)
        full = parser.parse_args(["--continual_calibration"])
        self.assertTrue(full.continual_calibration)
        args = parser.parse_args(["--continual_calibration_way", "5",
                                  "--continual_calibration_prior", "none"])
        args.way = 10
        cfg = ct.CalibrationConfig.from_args(args)
        self.assertEqual(cfg.way, 5)
        self.assertEqual(cfg.effective_prior_weight, 0)

    def test_invalid_config_and_capacity(self):
        for eps in (0, -1, float('nan'), float('inf'), 1e-100):
            with self.assertRaises(ValueError):
                replace(config(), variance_eps=eps).validate()
            with self.assertRaises(ValueError):
                stabilized_log_variance(torch.ones(1), eps)
        with self.assertRaises(ValueError):
            replace(config(), variance_mode='wrong').validate()
        with self.assertRaisesRegex(ValueError, 'M=1'):
            replace(config(), mean_weight=0, query_weight=0).validate(1)
        with self.assertRaisesRegex(ValueError, 'capacity'):
            ct.validate_patch_capacity(base_data().cache, config(), 17)

    def test_base_metadata_failure_before_extraction(self):
        with tempfile.TemporaryDirectory() as d:
            trainer = make_trainer(d)
            data = base_data()
            data.targets.pop()
            with patch.object(trainer, '_extract', side_effect=AssertionError('extraction reached')):
                with self.assertRaisesRegex(ValueError, 'disjoint'):
                    trainer._train_base(data)


class TestV11Statistics(unittest.TestCase):
    def test_log_floor_gradient_and_values(self):
        for mode in ('additive', 'clamp'):
            v = torch.tensor([0., 1e-6, 1e-3], requires_grad=True)
            y = stabilized_log_variance(v, 1e-5, mode)
            self.assertTrue(torch.isfinite(y).all())
            y.sum().backward()
            if mode == 'additive':
                torch.testing.assert_close(v.grad, 1/(v.detach() + 1e-5))
            else:
                torch.testing.assert_close(v.grad, torch.tensor([0., 0., 1000.]))

    def test_fp16_stats_and_single_center(self):
        for m in (1, 4, 8, 16, 32, 64):
            with self.subTest(m=m):
                x = F.normalize(torch.randn(2, m, 8), dim=-1).half()
                w = torch.ones(m).half()
                mean, var = weighted_token_moments(x, w)
                self.assertEqual(mean.dtype, torch.float32)
                self.assertEqual(var.dtype, torch.float32)
                for mode in ('additive', 'clamp'):
                    l_mean, l_var = prototype_moment_losses(x, w, x.flip(1), w,
                                                           variance_mode=mode)
                    self.assertLess(float(l_mean + l_var), 1e-9)
                    if m == 1:
                        _, zero_var = prototype_moment_losses(x, w, -x, w, variance_mode=mode)
                        self.assertEqual(float(zero_var), 0.)

    def test_full_gradient_below_floor(self):
        # Distinct, close centres (not exact collapse) have a real variance gradient.
        s = torch.tensor([[[1., 0.001], [1., -0.001]]], requires_grad=True)
        r = torch.tensor([[[1., 0.02], [1., -0.02]]])
        w = torch.ones(2)
        _, l = prototype_moment_losses(s, w, r, w, variance_mode='additive')
        grad, = torch.autograd.grad(l, s)
        self.assertGreater(float(grad.abs().sum()), 0.)
        _, l = prototype_moment_losses(s, w, r, w, variance_mode='clamp')
        grad, = torch.autograd.grad(l, s)
        self.assertEqual(float(grad.abs().sum()), 0.)

    def test_eb_raw_values_and_shrinkage_monotonicity(self):
        means = torch.tensor([[0., 0., 0.], [2., 2., 0.]])
        within = torch.tensor([[1., 9., 0.], [1., 9., 0.]])
        _, prior, details = empirical_bayes_channel_prior(means, within, shots=5, return_details=True)
        torch.testing.assert_close(details['raw_prior'], torch.tensor([1/1.2, 1/2.8, 0.]))
        self.assertAlmostEqual(float(prior[-1]), 1e-4, places=7)
        _, larger_k = empirical_bayes_channel_prior(means, within, shots=10)
        self.assertTrue(torch.all(larger_k >= prior))
        metrics = ct._prior_diagnostics(details, 1.5)
        self.assertAlmostEqual(metrics['eb_prior_floor_ratio'], 1/3, places=6)
        self.assertAlmostEqual(metrics['eb_prior_scale_clip_ratio'], 1/3, places=6)

    def test_kmeans_and_exact_roundtrip(self):
        features = torch.randn(128, 8, generator=torch.Generator().manual_seed(19))
        for m in (1, 4, 8, 16, 32, 64):
            a, w = spherical_kmeans(features, m, 3, seed=5)
            b, z = spherical_kmeans(features, m, 3, seed=5)
            self.assertTrue(torch.equal(a, b) and torch.equal(w, z))
            self.assertEqual(a.shape, (m, 8))
            self.assertTrue((w > 0).all())
            self.assertAlmostEqual(float(w.sum()), 1, places=6)
            memory = ClassPrototypeMemory(m)
            memory.add_class(0, a, w)
            state = memory.state_dict()
            restored = ClassPrototypeMemory(m)
            restored.load_state_dict(state)
            for name in ('features', 'weights'):
                self.assertTrue(torch.equal(state[name], restored.state_dict()[name]))
            with self.assertRaises(ValueError):
                ClassPrototypeMemory(m + 1).load_state_dict(state)


class TestV11Integration(unittest.TestCase):
    def test_m_and_prior_combinations_with_two_sessions(self):
        for m, prior, mode in ((1, 'eb', 'additive'), (4, 'identity', 'clamp'),
                               (8, 'none', 'additive')):
            with self.subTest(m=m, prior=prior), tempfile.TemporaryDirectory() as d:
                trainer = make_trainer(d)
                trainer.num_tokens = m
                trainer.memory = ClassPrototypeMemory(m)
                trainer.args.continual_calibration_prior = prior
                trainer.args.continual_calibration_variance_mode = mode
                trainer._train_base(base_data())
                before = trainer.memory.state_dict()
                meta = trainer.calibration_metadata
                self.assertEqual(meta['config']['prior'], prior)
                self.assertEqual(meta['num_tokens'], m)
                self.assertEqual(meta['variance_matching_degenerate'], m == 1)
                self.assertTrue(os.path.exists(os.path.join(d, 'calibration_channels.csv')))
                self.assertTrue(os.path.exists(os.path.join(d, 'calibration_diagnostics.json')))
                if prior == 'none':
                    self.assertEqual(meta['effective_prior_weight'], 0.)
                    self.assertEqual(meta['selected_validation']['weighted_prior_loss'], 0.)
                trainer._incremental_session(support_data(4, 42), 1)
                trainer._incremental_session(support_data(5, 43), 2)
                self.assertEqual(trainer.calibrated_class_ids, [4, 5])
                self.assertTrue(torch.equal(before['features'], trainer.memory.state_dict()['features'][:4]))
                self.assertTrue(torch.equal(before['weights'], trainer.memory.state_dict()['weights'][:4]))
                other = make_trainer(d)
                other.num_tokens, other.memory = m, ClassPrototypeMemory(m)
                other.load_checkpoint(os.path.join(d, 'continual_vsmr_S2.pth'))
                self.assertEqual(other.calibration_metadata['config']['prior'], prior)
                self.assertTrue(torch.equal(other.memory.state_dict()['features'], trainer.memory.state_dict()['features']))
                other.model.assert_incremental_parameter_contract()

    def test_v10_checkpoint_migration_preserves_eb_or_identity(self):
        with tempfile.TemporaryDirectory() as d:
            for prior in ('identity', 'eb'):
                trainer = make_trainer(d)
                trainer.args.continual_calibration_prior = prior
                trainer.args.continual_calibration_variance_mode = 'clamp'
                trainer._train_base(base_data())
                path = os.path.join(d, 'continual_vsmr_base.pth')
                old = torch.load(path, weights_only=False)
                for key in ('checkpoint_schema_version', 'experiment_config', 'implementation_version'):
                    old.pop(key)
                metadata = old['calibration']['metadata']
                metadata['version'] = 1
                metadata['config'].pop('variance_mode')
                metadata['config'].pop('variance_eps')
                torch.save(old, path)
                other = make_trainer(d)
                other.load_checkpoint(path)
                cfg = other.calibration_metadata['config']
                self.assertEqual((cfg['prior'], cfg['variance_mode'], cfg['variance_eps']), (prior, 'clamp', 1e-5))
                self.assertTrue(torch.equal(other.calibrator.bias, trainer.calibrator.bias))

    def test_cached_validation_preparation_is_once_per_episode(self):
        with tempfile.TemporaryDirectory() as d:
            trainer = make_trainer(d)
            trainer.model.freeze_for_incremental()
            cfg = replace(config(), episodes=4, validation_episodes=2)
            with patch.object(ct, '_prepare_episode', wraps=ct._prepare_episode) as call:
                ct.fit_prototype_calibrator(trainer.model, base_data().cache, cfg,
                                            iterations=2, num_tokens=4)
            self.assertEqual(call.call_count, 4 + 2)

    def test_prepared_episode_matches_recomputed_loss_and_gradient(self):
        with tempfile.TemporaryDirectory() as d:
            trainer = make_trainer(d)
            model = trainer.model
            model.requires_grad_(False).eval()
            cache, cfg = base_data().cache, config()
            episode = ct.sample_calibration_episode(cache['labels'], [0, 1], cfg, torch.Generator().manual_seed(7))
            cal = ChannelWisePrototypeCalibrator(8)
            cal.set_base_statistics(torch.zeros(8), torch.full((8,), .5))
            args = (model, cal, cache, episode, cfg, 4, 2, 1, 'cpu', 4.)
            fresh, _ = ct._episode_objective(*args)
            fresh_grads = torch.autograd.grad(fresh, tuple(cal.parameters()))
            prep = ct._prepare_episode(model, cache, episode, cfg, 4, 2, 1, 'cpu', 4.)
            cached, _ = ct._episode_objective(*args, prepared=ct._move_prepared(prep, 'cpu'))
            cached_grads = torch.autograd.grad(cached, tuple(cal.parameters()))
            torch.testing.assert_close(fresh, cached)
            for x, y in zip(fresh_grads, cached_grads):
                torch.testing.assert_close(x, y)

    def test_evaluation_reuses_banks_and_never_calls_calibrator(self):
        from PIL import Image
        from torch.utils.data import Dataset

        class TestImages(Dataset):
            def __init__(self):
                self.transform = lambda x: x

            def __len__(self):
                return 8

            def __getitem__(self, index):
                image = Image.new("RGB", (240, 240), (index * 20, 80, 140))
                return self.transform(image), index // 2

        with tempfile.TemporaryDirectory() as d:
            trainer = make_trainer(d)
            trainer.args.num_workers = 0
            trainer.args.continual_eval_batch_size = 2
            trainer._train_base(base_data())
            with patch.object(trainer.calibrator, 'forward', side_effect=AssertionError('inference calibrator')), \
                 patch.object(trainer, '_global_bank', wraps=trainer._global_bank) as global_calls, \
                 patch.object(trainer, '_context_prototypes', wraps=trainer._context_prototypes) as context_calls:
                metrics = trainer._evaluate(TestImages(), 0)
            self.assertEqual(global_calls.call_count, 1)
            self.assertEqual(context_calls.call_count, 1)
            self.assertEqual(metrics['evaluated_images'], 8)
            self.assertGreater(metrics['evaluation_seconds'], 0)
            self.assertGreater(metrics['evaluation_images_per_second'], 0)

    def test_frozen_projection_cache_matches_prompt_gradient(self):
        with tempfile.TemporaryDirectory() as d:
            trainer = make_trainer(d)
            trainer.model.freeze_for_incremental()
            context = trainer.model.context
            x = torch.randn(2, 8, 8)
            w = torch.full((2, 8), 1/8.)
            with torch.no_grad():
                k, v = context.project_tokens(x)
            a, _ = context.project_and_aggregate(x, w)
            ga, = torch.autograd.grad(a.square().sum() + a.sum(), context.shared_prompt)
            b, _ = context.aggregate(k, v, w)
            gb, = torch.autograd.grad(b.square().sum() + b.sum(), context.shared_prompt)
            torch.testing.assert_close(a, b)
            torch.testing.assert_close(ga, gb)


if __name__ == '__main__':
    unittest.main()
