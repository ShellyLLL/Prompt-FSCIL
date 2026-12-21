"""Synthetic integration checks for the experiment-only ablation controls."""
import tempfile
from pathlib import Path
import unittest

import torch

from models.base.continual_vsmr_model import ContinualVSMRViT, GlobalContextFusion
from test_continual_vsmr import DummyViTEncoder
from test_continual_vsmr_calibration_training import base_data, support_data, make_trainer


class TestScoreModes(unittest.TestCase):
    def test_only_selected_branch_receives_gradient(self):
        for mode in ("global", "context", "fused"):
            with self.subTest(mode=mode):
                fusion = GlobalContextFusion(score_mode=mode)
                g = torch.randn(2, 3, requires_grad=True)
                c = torch.randn(2, 3, requires_grad=True)
                result = fusion(g, c)
                result.sum().backward()
                if mode == "global":
                    self.assertTrue(torch.equal(result, g))
                    self.assertEqual(float(fusion.alpha), 1.0)
                    self.assertIsNone(c.grad)
                    self.assertIsNone(fusion.logit_alpha.grad)
                elif mode == "context":
                    self.assertTrue(torch.equal(result, c))
                    self.assertEqual(float(fusion.alpha), 0.0)
                    self.assertIsNone(g.grad)
                    self.assertIsNone(fusion.logit_alpha.grad)
                else:
                    self.assertIsNotNone(g.grad)
                    self.assertIsNotNone(c.grad)
                    self.assertIsNotNone(fusion.logit_alpha.grad)


class TestAblationIntegration(unittest.TestCase):
    def test_all_variants_base_and_increment(self):
        rows = {
            "full": ("fused", True, True, True),
            "wo_calibration": ("fused", False, True, True),
            "wo_adaptation": ("fused", True, False, False),
            "wo_global": ("context", True, True, True),
            "global_only": ("global", False, False, False),
            "wo_history": ("fused", True, True, False),
        }
        for name, (mode, calibrated, adapted, history) in rows.items():
            with self.subTest(variant=name), tempfile.TemporaryDirectory() as d:
                torch.manual_seed(11)
                tr = make_trainer(d, enabled=calibrated)
                tr.args.continual_score_mode = mode
                tr.args.continual_freeze_prompt = not adapted
                tr.args.continual_skip_checkpoint = name != "full"
                tr.args.continual_history_position_weight = 0.1 if history else 0.0
                tr.args.continual_history_relation_weight = 0.1 if history else 0.0
                tr.model = ContinualVSMRViT(tr.args, encoder=DummyViTEncoder())
                global_initial = tr.model.context.global_projection.weight.detach().clone()
                prompt_initial = tr.model.context.shared_prompt.detach().clone()
                tr._train_base(base_data())
                if mode == "context":
                    self.assertTrue(torch.equal(global_initial, tr.model.context.global_projection.weight))
                if mode == "global":
                    self.assertTrue(torch.equal(prompt_initial, tr.model.context.shared_prompt))
                before = tr.model.context.shared_prompt.detach().clone()
                tr._incremental_session(support_data(4, 53), 1)
                self.assertEqual(tr.classes, list(range(5)))
                self.assertEqual(tr.calibrator is not None, calibrated)
                self.assertEqual(tr.calibrated_class_ids, [4] if calibrated else [])
                train = [x for x in tr.logs if x["stage"] == "incremental_train"]
                skipped = [x for x in tr.logs if x["stage"] == "incremental_skipped"]
                if adapted:
                    self.assertEqual(len(train), tr.args.epochs_new)
                    self.assertFalse(skipped)
                    self.assertEqual([n for n, p in tr.model.named_parameters() if p.requires_grad],
                                     ["context.shared_prompt"])
                    if not history:
                        self.assertTrue(all(x["loss"] == x["classification"] for x in train))
                else:
                    self.assertTrue(torch.equal(before, tr.model.context.shared_prompt))
                    self.assertFalse(train)
                    self.assertEqual([x["prompt_updates"] for x in skipped], [0])
                    self.assertFalse(any(p.requires_grad for p in tr.model.parameters()))
                # The final report calls the same checkpoint gate as Base and increment.
                tr.args.sessions = 2
                for s, a in enumerate((0.9, 0.6)):
                    tr.session_records.append({"session": s, "seen_classes": 4 + s,
                                               "class_average_accuracy": a, "sample_accuracy": a,
                                               "evaluation_samples": 10})
                summary = tr._write_final_report(1.0)
                self.assertAlmostEqual(summary["ACC_percent"], 75)
                self.assertAlmostEqual(summary["HM_percent"], 72)
                self.assertAlmostEqual(summary["PD_percentage_points"], 30)
                files = {p.name for p in Path(d).glob("*.pth")}
                self.assertEqual(files, {"continual_vsmr_base.pth", "continual_vsmr_S1.pth",
                                         "continual_vsmr_final.pth"} if name == "full" else set())


if __name__ == "__main__":
    unittest.main()
