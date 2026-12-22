import copy
from dataclasses import replace
import os
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

from models.base.continual_vsmr import ClassPrototypeMemory
from models.base.continual_vsmr_calibration import ChannelWisePrototypeCalibrator, support_channel_variance
from models.base.continual_vsmr_calibration_training import (
    CalibrationConfig, fit_prototype_calibrator, sample_calibration_episode,
    split_calibration_classes,
)
from models.base.continual_vsmr_model import ContinualVSMRViT
from models.base.continual_vsmr_trainer import ContinualVSMRFSCILTrainer
from test_continual_vsmr import DummyViTEncoder, SyntheticFeatureDataset


def config():
    return CalibrationConfig(shots=2, reference_shots=2, query_shots=2,
                             way=1, old_way=1, episodes=2, validation_episodes=1,
                             validate_every=1, validation_fraction=0.5)


def base_data(seed=31):
    data = SyntheticFeatureDataset([c for c in range(4) for _ in range(6)], seed)
    generator = torch.Generator().manual_seed(seed + 1)
    data.cache["patches"] = F.normalize(torch.randn(24, 8, 8, generator=generator), dim=-1)
    return data


def make_trainer(directory, enabled=True):
    settings = {"continual_calibration_" + k: v for k, v in config().__dict__.items()
                if k != "shots"}
    args = SimpleNamespace(
        vsmr_prompt_temperature=1.0, continual_global_init=0.5,
        base_class=4, way=1, shot=2, epochs_base=1, epochs_new=1,
        continual_kmeans_iterations=2,
        continual_feature_batch_size=8, continual_prompt_lr=1e-3,
        continual_prompt_weight_decay=0.0, vsmr_lr=1e-3, vsmr_weight_decay=0.0,
        continual_history_position_weight=0.1, continual_history_relation_weight=0.1,
        vsmr_logit_scale=4.0, continual_calibration=enabled, **settings,
    )
    trainer = ContinualVSMRFSCILTrainer.__new__(ContinualVSMRFSCILTrainer)
    trainer.args = args
    trainer.device = torch.device("cpu")
    trainer.seed, trainer.num_tokens, trainer.kmeans_iterations = 11, 16, 2
    trainer.logit_scale = 4.0
    trainer.model = ContinualVSMRViT(args, encoder=DummyViTEncoder())
    trainer.memory = ClassPrototypeMemory(16)
    trainer.global_prototypes, trainer.birth_prototypes = {}, {}
    trainer.reference_relations = None
    trainer.reference_relation_classes, trainer.classes = [], []
    trainer.session_records, trainer.confusion_matrices, trainer.timings = [], {}, {}
    trainer.calibrator, trainer.calibration_metadata, trainer.calibrated_class_ids = None, {}, []
    trainer.save_dir = directory
    trainer.logs = []
    trainer._log = trainer.logs.append
    trainer._extract = lambda dataset, batch_size=None: dataset.cache
    return trainer


def support_data(class_id, seed):
    data = SyntheticFeatureDataset([class_id] * 2, seed)
    data.cache["patches"] = F.normalize(torch.randn(2, 8, 8,
        generator=torch.Generator().manual_seed(seed + 1)), dim=-1)
    return data


class TestCalibrationEpisodes(unittest.TestCase):
    def test_class_isolation_and_image_disjointness_are_reproducible(self):
        labels = base_data().cache["labels"]
        cfg = config()
        train, validation = split_calibration_classes(labels, cfg, 7)
        self.assertFalse(set(train) & set(validation))
        self.assertEqual(sorted(train + validation), [0, 1, 2, 3])
        self.assertEqual((train, validation), split_calibration_classes(labels, cfg, 7))
        a = sample_calibration_episode(labels, train, cfg, torch.Generator().manual_seed(8))
        b = sample_calibration_episode(labels, train, cfg, torch.Generator().manual_seed(8))
        self.assertEqual(a[0], b[0])
        for class_id, split_a, split_b in zip(a[0], a[1], b[1]):
            all_indices = torch.cat(list(split_a.values()))
            self.assertEqual(len(all_indices.unique()), 6)
            self.assertTrue(torch.all(labels[all_indices] == class_id))
            for key in split_a:
                self.assertTrue(torch.equal(split_a[key], split_b[key]))

    def test_rejects_insufficient_images_classes_and_invalid_weights(self):
        with self.assertRaisesRegex(ValueError, "base classes"):
            split_calibration_classes(torch.arange(3).repeat_interleave(6), config(), 1)
        with self.assertRaisesRegex(ValueError, "disjoint"):
            split_calibration_classes(torch.arange(4).repeat_interleave(5), config(), 1)
        for cfg in (replace(config(), lr=float("nan")), replace(config(), variance_weight=-1),
                    replace(config(), validation_fraction=1), replace(config(), way=0)):
            with self.assertRaises(ValueError):
                cfg.validate()

    def test_eb_prior_target_is_within_scale_bounds(self):
        calibrator = ChannelWisePrototypeCalibrator(8, log_scale_limit=0.2)
        calibrator.set_base_statistics(torch.zeros(8), torch.full((8,), 1e-4))
        self.assertAlmostEqual(float(calibrator.prior_loss().detach()), 0.2 ** 2, places=6)
        calibrator.prior_loss().backward()
        self.assertTrue(torch.isfinite(calibrator.raw_log_scale.grad).all())


class TestCalibrationFit(unittest.TestCase):
    def test_fit_changes_only_calibrator_and_selects_against_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            torch.manual_seed(10)
            trainer = make_trainer(directory)
            trainer.model.freeze_for_incremental()
            before = copy.deepcopy(trainer.model.state_dict())
            random_state = torch.random.get_rng_state().clone()
            calibrator, metadata = fit_prototype_calibrator(
                trainer.model, base_data().cache, config(), iterations=2,
                logit_scale=4, seed=11, log=trainer._log,
            )
            for name, value in trainer.model.state_dict().items():
                self.assertTrue(torch.equal(before[name], value), name)
            self.assertTrue(all(p.grad is None for p in trainer.model.parameters()))
            self.assertTrue(torch.equal(random_state, torch.random.get_rng_state()))
            trainer.model.assert_incremental_parameter_contract()
            self.assertTrue(all(not p.requires_grad for p in calibrator.parameters()))
            self.assertEqual(metadata["selection_metric"], "fused_query_ce")
            self.assertLessEqual(metadata["selected_validation"]["fused_query_ce"],
                                 metadata["identity_validation"]["fused_query_ce"])
            for metric in ("fused_accuracy", "new_fused_accuracy"):
                self.assertGreaterEqual(metadata["selected_validation"][metric] + 1e-7,
                                        metadata["identity_validation"][metric])
            self.assertFalse(set(metadata["train_classes"]) & set(metadata["validation_classes"]))
            for key in ("cls", "patches", "labels", "support", "reference", "query"):
                self.assertNotIn(key, metadata)
            self.assertTrue(any(row["stage"] == "calibration_train" for row in trainer.logs))

    def test_identity_is_kept_when_training_does_not_improve_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            trainer = make_trainer(directory)
            trainer.model.freeze_for_incremental()
            calibrator, metadata = fit_prototype_calibrator(
                trainer.model, base_data().cache, replace(config(), lr=1e-30), iterations=2,
            )
            self.assertEqual(metadata["selected_step"], 0)
            self.assertTrue(torch.equal(calibrator.scale, torch.ones(8)))
            self.assertTrue(torch.equal(calibrator.bias, torch.zeros(8)))

    def test_validation_classes_cannot_influence_training_statistics(self):
        data = base_data().cache
        train, validation = split_calibration_classes(data["labels"], config(), 19)
        altered = {key: value.clone() for key, value in data.items()}
        for class_id in validation:
            altered["patches"][altered["labels"] == class_id] *= -1
        # No optimizer step: compare the independently estimated buffers.
        from models.base.continual_vsmr_calibration_training import _training_statistics
        a = _training_statistics(data, train, config(), 16, 2, 19, "cpu")
        b = _training_statistics(altered, train, config(), 16, 2, 19, "cpu")
        self.assertTrue(all(torch.equal(x, y) for x, y in zip(a, b)))

    def test_failure_restores_model_trainability(self):
        with tempfile.TemporaryDirectory() as directory:
            trainer = make_trainer(directory)
            trainer.model.freeze_for_incremental()
            with patch("models.base.continual_vsmr_calibration_training._episode_objective",
                       side_effect=RuntimeError("injected")):
                with self.assertRaisesRegex(RuntimeError, "injected"):
                    fit_prototype_calibrator(trainer.model, base_data().cache,
                                             config(), iterations=2)
            trainer.model.assert_incremental_parameter_contract()


class TestBCMPCTrainerIntegration(unittest.TestCase):
    def test_base_is_identical_when_calibration_is_enabled(self):
        with tempfile.TemporaryDirectory() as directory:
            torch.manual_seed(41)
            baseline = make_trainer(directory, enabled=False)
            torch.manual_seed(41)
            calibrated = make_trainer(directory, enabled=True)
            baseline._train_base(base_data())
            calibrated._train_base(base_data())
            for key, value in baseline.model.state_dict().items():
                self.assertTrue(torch.equal(value, calibrated.model.state_dict()[key]), key)
            for a, b in zip(baseline.memory.tensors("cpu"), calibrated.memory.tensors("cpu")):
                self.assertTrue(torch.equal(a, b))
            for key in baseline.global_prototypes:
                self.assertTrue(torch.equal(baseline.global_prototypes[key],
                                            calibrated.global_prototypes[key]))

    def test_two_sessions_calibrate_once_restore_and_preserve_history(self):
        with tempfile.TemporaryDirectory() as directory:
            torch.manual_seed(42)
            trainer = make_trainer(directory)
            trainer._train_base(base_data())
            # Make the transform observably non-identity regardless of model selection.
            with torch.no_grad():
                trainer.calibrator.bias.copy_(torch.linspace(-0.1, 0.1, 8))
            base_memory = trainer.memory.state_dict()["features"].clone()
            base_birth = {k: v.clone() for k, v in trainer.birth_prototypes.items()}
            support = support_data(4, 43)
            raw = trainer._class_tokens(support.cache["patches"], support.cache["labels"], [4])
            raw_tokens, weights, _ = raw.tensors("cpu")
            expected = ClassPrototypeMemory(16)
            variance = support_channel_variance(support.cache["patches"], [torch.arange(2)])
            expected.add_class(4, trainer.calibrator(raw_tokens, variance)[0], weights[0])
            with patch.object(trainer.calibrator, "forward", wraps=trainer.calibrator.forward) as call:
                trainer._incremental_session(support, 1)
                self.assertEqual(call.call_count, 1)
            stored = trainer.memory.state_dict()["features"]
            self.assertTrue(torch.equal(stored[:4], base_memory))
            self.assertTrue(torch.equal(stored[4], expected.state_dict()["features"][0]))
            self.assertEqual(trainer.calibrated_class_ids, [4])
            diagnostics = [row for row in trainer.logs if row["stage"] == "calibration_support_effect"]
            self.assertEqual([row["phase"] for row in diagnostics],
                             ["before_prompt_update", "after_prompt_update"])
            self.assertTrue(all(row["data"] == "current_support_only" for row in diagnostics))
            self.assertTrue(all(row["new_context_shift_l2"] > 0 for row in diagnostics))
            self.assertTrue(all("calibrated_fused_ce" in row for row in diagnostics))
            for key in base_birth:
                self.assertTrue(torch.equal(base_birth[key], trainer.birth_prototypes[key]))
            checkpoint_path = os.path.join(directory, "continual_vsmr_S1.pth")
            state = torch.load(checkpoint_path, weights_only=False)
            self.assertEqual(state["method"], "BCMPC-VSMR-V1.0")
            self.assertNotIn("patches", state["calibration"])
            self.assertTrue(all(v.ndim <= 1 for v in state["calibration"]["state_dict"].values()))
            restored = make_trainer(directory)
            restored.load_checkpoint(checkpoint_path)
            self.assertTrue(torch.equal(restored.calibrator.bias, trainer.calibrator.bias))
            self.assertEqual(restored.calibrated_class_ids, [4])
            old_state = restored.memory.state_dict()["features"].clone()
            old_birth = {k: v.clone() for k, v in restored.birth_prototypes.items()}
            with patch.object(restored.calibrator, "forward", wraps=restored.calibrator.forward) as call:
                restored._incremental_session(support_data(5, 44), 2)
                self.assertEqual(call.call_count, 1)
            self.assertTrue(torch.equal(old_state, restored.memory.state_dict()["features"][:5]))
            for key, value in old_birth.items():
                self.assertTrue(torch.equal(value, restored.birth_prototypes[key]))
            restored.model.assert_incremental_parameter_contract()
            self.assertTrue(all(p.grad is None for p in restored.calibrator.parameters()))

    def test_enabled_without_calibrator_fails_before_memory_mutation(self):
        with tempfile.TemporaryDirectory() as directory:
            trainer = make_trainer(directory)
            with self.assertRaisesRegex(RuntimeError, "no fitted calibrator"):
                trainer._incremental_session(support_data(4, 45), 1)
            self.assertEqual(len(trainer.memory), 0)

    def test_corrupt_calibration_provenance_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            trainer = make_trainer(directory)
            trainer._train_base(base_data())
            path = os.path.join(directory, "continual_vsmr_base.pth")
            state = torch.load(path, weights_only=False)
            state["calibration"]["calibrated_class_ids"] = [0]
            torch.save(state, path)
            with self.assertRaisesRegex(RuntimeError, "provenance"):
                make_trainer(directory).load_checkpoint(path)

    def test_missing_calibration_state_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            trainer = make_trainer(directory)
            trainer._train_base(base_data())
            path = os.path.join(directory, "continual_vsmr_base.pth")
            state = torch.load(path, weights_only=False)
            del state["calibration"]
            torch.save(state, path)
            with self.assertRaisesRegex(RuntimeError, "missing its calibration"):
                make_trainer(directory).load_checkpoint(path)


if __name__ == "__main__":
    unittest.main()
