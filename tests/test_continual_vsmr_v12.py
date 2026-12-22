"""Numerical contracts for the three revised mechanisms."""
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

from models.base.continual_vsmr import ClassPrototypeMemory, pairwise_cosine_matrix
from models.base.continual_vsmr_adaptation import history_penalties, support_loo_scores
from models.base.continual_vsmr_calibration import ChannelWisePrototypeCalibrator
from models.base.continual_vsmr_calibration_training import improves_over_identity
from models.base.continual_vsmr_model import PromptGuidedVisualContext
from test_continual_vsmr_calibration_training import base_data, make_trainer, support_data


class TestPromptV12(unittest.TestCase):
    def test_attention_matches_scaled_cosine_and_empirical_weights(self):
        torch.manual_seed(3)
        context = PromptGuidedVisualContext(8)
        sample = torch.randn(4, 2, 8)
        mass = torch.tensor([.2, .8])
        _, actual = context.project_and_aggregate(sample, mass)
        query = F.normalize(context.query_projection(context.shared_prompt), dim=-1)
        keys = F.normalize(context.key_projection(sample), dim=-1)
        logits = (query * keys).sum(-1) * 8**0.5 + mass.log()
        torch.testing.assert_close(actual, logits.softmax(-1))
        _, enlarged = context.project_and_aggregate(sample * 5, mass)
        torch.testing.assert_close(actual, enlarged)

    def test_class_conditioned_correction_and_identity(self):
        cal = ChannelWisePrototypeCalibrator(3)
        cal.set_base_statistics(torch.zeros(3))
        cal.set_base_within(torch.ones(3))
        tokens = torch.eye(3)[:2].repeat(2, 1, 1)
        variance = torch.tensor([[0., 0., 0.], [1., 1., 1.]])
        torch.testing.assert_close(cal(tokens, variance), tokens)
        with torch.no_grad():
            cal.bias[2] = 1
        out = cal(tokens, variance)
        torch.testing.assert_close(out[0], tokens[0])
        self.assertGreater(float(out[1, 0, 2].detach()), 0)
        torch.testing.assert_close(cal(tokens.flip(1), variance), out.flip(1))

    def test_selection_keeps_identity_on_tie_or_new_class_regression(self):
        base = dict(fused_query_ce=.5, fused_accuracy=.8, new_fused_accuracy=.7)
        self.assertFalse(improves_over_identity(base, base, base))
        self.assertFalse(improves_over_identity(dict(base, fused_query_ce=.3, new_fused_accuracy=.69),
                                                base, base))
        self.assertTrue(improves_over_identity(dict(base, fused_query_ce=.4), base, base))

    def test_loo_uses_other_shots_for_positive_and_keeps_old_scores(self):
        x = torch.eye(4, requires_grad=True)
        labels = torch.tensor([1, 1, 2, 2])
        bank = torch.stack([x[0], x[1], x[2]]).detach()
        scores = support_loo_scores(x, labels, 1, bank, 2.)
        torch.testing.assert_close(scores[:, 0], 2 * x[:, 0])
        torch.testing.assert_close(scores.gather(1, labels[:, None]), torch.zeros(4, 1))
        F.cross_entropy(scores, labels).backward()
        self.assertTrue(torch.isfinite(x.grad).all())

    def test_small_drift_remains_detectable_and_zero_drift_is_stable(self):
        birth = torch.eye(3)
        reference = pairwise_cosine_matrix(birth)
        for drift in (0., 1e-5):
            current = birth.clone()
            current[0, 1] = drift
            current.requires_grad_()
            p, r = history_penalties(current, birth, pairwise_cosine_matrix(current), reference)
            (p + r).backward()
            self.assertTrue(torch.isfinite(current.grad).all())
            if drift:
                self.assertGreater(float(p.detach()), 0)
                self.assertGreater(float(r.detach()), 0)
            else:
                self.assertEqual(float((p + r).detach()), 0.)
                self.assertEqual(float(current.grad.norm()), 0.)

    def test_m2_end_to_end_prompt_updates_and_restore(self):
        with tempfile.TemporaryDirectory() as directory:
            torch.manual_seed(33)
            trainer = make_trainer(directory)
            trainer.num_tokens = 2
            trainer.memory = ClassPrototypeMemory(2)
            trainer.args.epochs_new = 3
            trainer._train_base(base_data())
            fit, = [x for x in trainer.logs if x["stage"] == "fusion_fit"]
            self.assertGreaterEqual(fit["accuracy_after"], fit["accuracy_before"])
            before = trainer.model.context.shared_prompt.detach().clone()
            trainer._incremental_session(support_data(4, 22), 1)
            self.assertFalse(torch.equal(before, trainer.model.context.shared_prompt))
            logs = [x for x in trainer.logs if x["stage"] == "incremental_train"]
            self.assertGreater(logs[-1]["prompt_delta_norm"], 0)
            self.assertGreater(logs[-1]["weighted_position"], 0)
            self.assertGreater(logs[-1]["weighted_relation"], 0)
            self.assertIsNotNone(logs[-1]["support_loo_ce"])
            restored = make_trainer(directory)
            restored.args.epochs_new = trainer.args.epochs_new
            restored.memory = ClassPrototypeMemory(2)
            restored.load_checkpoint(Path(directory) / "continual_vsmr_S1.pth")
            self.assertTrue(restored.model.context.cosine_attention)
            torch.testing.assert_close(restored.calibrator.base_within, trainer.calibrator.base_within)
            torch.testing.assert_close(restored.model.fusion.alpha, trainer.model.fusion.alpha)
            for instance in (trainer, restored):
                instance._incremental_session(support_data(5, 33), 2)
            torch.testing.assert_close(restored.model.context.shared_prompt, trainer.model.context.shared_prompt)
            torch.testing.assert_close(restored.memory.tensors("cpu")[0], trainer.memory.tensors("cpu")[0])

    def test_pre_v12_checkpoint_uses_original_attention(self):
        with tempfile.TemporaryDirectory() as directory:
            trainer = make_trainer(directory, enabled=False)
            trainer.model.context.cosine_attention = False
            trainer._train_base(base_data())
            file = Path(directory) / "continual_vsmr_base.pth"
            old = torch.load(file, weights_only=False)
            old.pop("attention_mode")
            old["implementation_version"] = "1.1"
            torch.save(old, file)
            restored = make_trainer(directory, enabled=False)
            restored.load_checkpoint(file)
            self.assertFalse(restored.model.context.cosine_attention)
            torch.testing.assert_close(restored._context_prototypes()[1], trainer._context_prototypes()[1])
