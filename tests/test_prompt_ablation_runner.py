"""Orchestration checks that run without CUDA, torch or real dataset images."""
import contextlib
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

from run_script import prompt_ablation as ab


def fake_trainer(cmd, cwd=None, env=None, stdout=None, stderr=None, **kwargs):
    if cmd[1] == "-c":  # CUDA probe only
        return SimpleNamespace(returncode=0)
    dataset = cmd[cmd.index("-dataset") + 1]
    dest = Path(cmd[cmd.index("-out") + 1])
    variant = dest.name
    config = ab.expected_config(ab.arguments(["--epochs-base", "2", "--epochs-new", "1"]), dataset, variant)
    assert env["CUDA_VISIBLE_DEVICES"] == config["gpu"]
    run = dest / "fake_trainer"
    run.mkdir()
    config["calibration_config"] = ({"shots": 5, "reference_shots": 10, "query_shots": 15,
                                      "way": config["way"]} if config["calibration_enabled"] else None)
    ab.save_json(run / "config.json", config)
    curve = [90.0] + [60.0] * (config["sessions"] - 1)
    metrics = ab.calculate_metrics(curve)
    ab.save_json(run / "summary.json", dict(metrics, session_ids=list(range(config["sessions"])),
        incremental_objective=config["incremental_objective"],
        session_class_average_accuracy_percent=curve, final_session_accuracy_percent=60.0))
    for name in ("session_metrics.csv", "summary.txt", "session_metrics.json"):
        (run / name).write_text("synthetic test only", encoding="utf-8")
    logs = [{"stage": "base_train", "epoch": e} for e in (1, 2)]
    if config["calibration_enabled"]:
        logs.append({"stage": "calibration_selected", "selected_step": 0})
    for s in range(1, config["sessions"]):
        logs.append({"stage": "incremental_skipped", "session": s, "prompt_updates": 0}
                    if config["continual_freeze_prompt"] else
                    {"stage": "incremental_train", "session": s, "epoch": 1,
                     "bank_ce": 1.0, "classification": 1.0, "loss": 1.0,
                     "weighted_position": 0.0, "weighted_relation": 0.0})
    (run / "metrics.jsonl").write_text("".join(json.dumps(x) + "\n" for x in logs), encoding="utf-8")
    if variant == "full":
        for name in ("base", "final", *(f"S{s}" for s in range(1, config["sessions"]))):
            (run / f"continual_vsmr_{name}.pth").write_bytes(b"synthetic checkpoint")
    return SimpleNamespace(returncode=0)


class TestAblationRunner(unittest.TestCase):
    def test_commands_gpu_modes_and_weight_policy(self):
        args = ab.arguments([])
        self.assertEqual((args.epochs_base, args.epochs_new, args.seed, args.batch_size, args.query_shots),
                         (50, 20, 1, 128, 15))
        for dataset, gpu in (("mini_imagenet", 2), ("cifar100", 4), ("cub200", 0)):
            self.assertEqual(ab.gpu_env(dataset)["CUDA_VISIBLE_DEVICES"], str(gpu))
            for variant, (mode, calibration, adaptation, history) in ab.VARIANTS.items():
                cmd = ab.command(args, dataset, variant, Path("/tmp/example"))
                self.assertEqual(cmd[cmd.index("-gpu") + 1], str(gpu))
                self.assertEqual(cmd[cmd.index("--continual_score_mode") + 1], mode)
                self.assertEqual("--continual_calibration" in cmd, calibration)
                self.assertEqual("--continual_freeze_prompt" in cmd, not adaptation)
                self.assertEqual("--continual_skip_checkpoint" in cmd, variant != "full")
                for key in ("--continual_history_position_weight", "--continual_history_relation_weight"):
                    self.assertEqual(float(cmd[cmd.index(key) + 1]), 0.1 if history else 0.0)

    def test_signed_differences_include_regressions_and_skip_failed_pairs(self):
        full = dict(dataset="cub200", seed=1, variant="full", status="complete",
                    incremental_objective=ab.INCREMENTAL_OBJECTIVE,
                    ACC_percent=82, final_acc_percent=79, HM_percent=83, PD_percentage_points=8)
        control = dict(full, variant="wo_global", ACC_percent=83, PD_percentage_points=10)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "diff.csv"
            ab.write_gains(path, [full, control, dict(control, seed=2),
                                  dict(control, status="failed"),
                                  dict(control, incremental_objective="legacy")])
            with path.open() as f:
                diff, = csv.DictReader(f)
            self.assertEqual(float(diff["AA_gain_pp"]), -1)
            self.assertEqual(float(diff["PD_reduction_pp"]), 2)
            self.assertEqual(diff["incremental_objective"], ab.INCREMENTAL_OBJECTIVE)

    def test_metrics(self):
        result = ab.calculate_metrics([90, 80, 60])
        self.assertAlmostEqual(result["ACC_percent"], 230 / 3)
        self.assertEqual(result["HM_percent"], 72)
        self.assertEqual(result["PD_percentage_points"], 30)
        self.assertEqual(ab.calculate_metrics([0, 0])["HM_percent"], 0)
        with self.assertRaises(ValueError):
            ab.calculate_metrics([float("nan")])

    def test_dry_run_has_18_commands_and_no_output_directory(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "dry"
            target = io.StringIO()
            with contextlib.redirect_stdout(target):
                self.assertEqual(ab.main(["--dry-run", "--out", str(out)]), 0)
            lines = target.getvalue().splitlines()
            self.assertEqual(len(lines), 18)
            for gpu in (2, 4, 0):
                self.assertEqual(sum(l.startswith(f"CUDA_VISIBLE_DEVICES={gpu} ") for l in lines), 6)
            self.assertFalse(out.exists())

    def test_simulated_all_18_outputs_and_rejects_bad_results(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "run"
            with patch.object(ab, "git_head", return_value="synthetic"), patch.object(
                    ab.subprocess, "run", side_effect=fake_trainer), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(ab.main(["--epochs-base", "2", "--epochs-new", "1", "--out", str(out)]), 0)
            rows = json.loads((out / "ablation_results.json").read_text())
            self.assertEqual(len(rows), 18)
            self.assertEqual(len((out / "full_vs_ablation.csv").read_text().splitlines()), 16)
            self.assertTrue(all(r["status"] == "complete" for r in rows))
            self.assertEqual({r["incremental_objective"] for r in rows}, {ab.INCREMENTAL_OBJECTIVE})
            config = json.loads((out / "experiment_config.json").read_text(encoding="utf-8"))
            self.assertEqual(config["incremental_objective"], ab.INCREMENTAL_OBJECTIVE)
            for dataset in ab.DATASETS:
                self.assertEqual(sum(r["dataset"] == dataset for r in rows), 6)
                self.assertTrue((out / dataset / "ablation_results.csv").is_file())
            args = ab.arguments(["--epochs-base", "2", "--epochs-new", "1"])
            dest = out / "cub200" / "wo_global"
            run = dest / "fake_trainer"
            p = run / "summary.json"
            bad = json.loads(p.read_text())
            bad["session_ids"].pop()
            ab.save_json(p, bad)
            with self.assertRaisesRegex(ValueError, "incomplete"):
                ab.summarize(args, "cub200", "wo_global", dest)

    def test_rejects_wrong_incremental_loss(self):
        cfg = {"epochs_base": 1, "epochs_new": 1, "sessions": 2,
               "calibration_enabled": False, "continual_freeze_prompt": False}
        epoch = dict(stage="incremental_train", session=1, epoch=1, classification=1.0,
                     bank_ce=1.0, loss=1.3, weighted_position=0.1, weighted_relation=0.2)
        cases = [
            ({"support_loo_ce": 0.5}, "leave-one-out"),
            ({"classification": 0.75}, "classification must equal"),
            ({"loss": 1.0}, "loss must equal"),
        ]
        with tempfile.TemporaryDirectory() as d:
            run = Path(d)
            for updates, message in cases:
                with self.subTest(updates=updates):
                    records = [{"stage": "base_train", "epoch": 1}, dict(epoch, **updates)]
                    (run / "metrics.jsonl").write_text(
                        "".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, message):
                        ab.verify_training_log(run, cfg)


if __name__ == "__main__":
    unittest.main()
