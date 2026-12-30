"""CPU-only checks of the V1.2 loss matrix, scheduling and Full reuse."""
import contextlib
import csv
import io
import json
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from run_script import prompt_knowledge_ablation as ka

ab = ka.runner


def fake_report(dest, cfg):
    run = dest / "trainer"
    run.mkdir(parents=True)
    sessions = range(cfg["sessions"])
    cfg["calibration_config"] = {"shots": 5, "reference_shots": 10, "query_shots": 15,
                                 "way": cfg["way"]}
    ab.save_json(run / "config.json", cfg)
    curve = [90.0] + [70.0] * (len(sessions) - 1)
    ab.save_json(run / "summary.json", dict(ab.calculate_metrics(curve), session_ids=list(sessions),
                 incremental_objective=cfg["incremental_objective"],
                 session_class_average_accuracy_percent=curve, final_session_accuracy_percent=70.0))
    ab.save_json(run / "session_metrics.json", [
        dict(session=i, current_new_class_average_accuracy=i / 100 if i else None) for i in sessions])
    for name in ("session_metrics.csv", "summary.txt"):
        (run / name).touch()
    events = [{"stage": "base_train", "epoch": 1}, {"stage": "calibration_selected", "selected_step": 0}]
    events.extend(dict(stage="incremental_train", session=s, epoch=1, bank_ce=1.0,
                       classification=1.0, loss=1.0, weighted_position=0.0, weighted_relation=0.0)
                  for s in sessions[1:])
    (run / "metrics.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")


class TestKnowledgeRunner(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.full = self.root / "previous"
        self.out = self.root / "new"
        self.opts = ["--out", str(self.out), "--epochs-base", "1", "--epochs-new", "1"]
        self.args = ab.arguments(self.opts)

    def test_matrix(self):
        for variant, expected in {
            "classification_only": (0, 0, 1, 0, "none"),
            "wo_prototype_statistics": (0, 0, 1, 0.001, "eb"),
            "wo_eb_prior": (1, 0.1, 1, 0, "none"),
        }.items():
            cfg = ka.control_config(self.args, "cub200", variant)
            cmd = ab.command(self.args, "cub200", variant, self.out, config=cfg)
            keys = ["mean_weight", "variance_weight", "query_weight", "prior_weight", "prior"]
            values = [cmd[cmd.index("--continual_calibration_" + k) + 1] for k in keys]
            self.assertEqual((*map(float, values[:-1]), values[-1]), expected)
            self.assertIn("--continual_calibration", cmd)
            self.assertIn("--continual_skip_checkpoint", cmd)
            self.assertNotIn("--continual_freeze_prompt", cmd)
            self.assertEqual(cmd[cmd.index("--continual_score_mode") + 1], "fused")

    def test_preview_never_launches_full(self):
        output = io.StringIO()
        with patch.object(ab, "ROOT", self.root), patch.object(ab.subprocess, "run") as run, \
                contextlib.redirect_stdout(output), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(ka.main(self.opts + ["--dry-run"]), 0)
            with self.assertRaises(SystemExit):
                ka.main(self.opts + ["--variants", "full"])
            run.assert_not_called()
        self.assertEqual(len(output.getvalue().splitlines()), 9)
        self.assertFalse(self.out.exists())

    def test_mismatched_full_rejected_before_launch(self):
        cfg = ab.expected_config(self.args, "cub200", "full")
        fake_report(self.full / "cub200/full", dict(cfg, seed=999, implementation_version="1.2"))
        with patch.object(ab.subprocess, "run") as run, contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                ka.main(self.opts + ["--dataset", "cub200", "--full-root", str(self.full)])
            run.assert_not_called()
        self.assertFalse(self.out.exists())

    def test_full_with_loo_cannot_be_reused(self):
        cfg = ab.expected_config(self.args, "cub200", "full")
        cfg.update(implementation_version="1.2",
                   incremental_objective="all_seen_ce_and_support_loo_with_rms_history")
        fake_report(self.full / "cub200/full", cfg)
        self.args.full_root = self.full
        with self.assertRaisesRegex(ValueError, "incremental_objective"):
            ka.load_full(self.args, "cub200")

    def test_autodiscovery_requires_one_unambiguous_root(self):
        folder = self.root / "checkpoint/prompt_ablation"
        with patch.object(ab, "ROOT", self.root):
            self.assertIsNone(ka.find_full_root(ab.DATASETS))
            for dataset in ab.DATASETS:
                cfg = ab.expected_config(self.args, dataset, "full")
                fake_report(folder / "first" / dataset / "full", cfg)
                fake_report(folder / "old" / dataset / "full",
                            dict(cfg, incremental_objective="all_seen_ce_and_support_loo_with_rms_history"))
            self.assertEqual(ka.find_full_root(ab.DATASETS), folder / "first")
            fake_report(folder / "second/cub200/full", ab.expected_config(self.args, "cub200", "full"))
            with self.assertRaisesRegex(ValueError, "Multiple"):
                ka.find_full_root(["cub200"])

    def test_three_parallel_workers_nine_controls_three_read_only_references(self):
        for dataset in ab.DATASETS:
            cfg = ab.expected_config(self.args, dataset, "full")
            fake_report(self.full / dataset / "full", dict(cfg, implementation_version="1.2"))

        def snapshot():
            return {f: f.read_bytes() for f in self.full.rglob("*") if f.is_file()}

        before = snapshot()
        barrier = threading.Barrier(3, timeout=10)
        runs = {d: [] for d in ab.DATASETS}

        def trainer(cmd, **kwargs):
            if cmd[1] == "-c":
                return SimpleNamespace(returncode=0)
            dest = Path(cmd[cmd.index("-out") + 1])
            dataset = cmd[cmd.index("-dataset") + 1]
            self.assertEqual(kwargs["env"]["CUDA_VISIBLE_DEVICES"], str(ab.DATASETS[dataset][0]))
            if not runs[dataset]:
                barrier.wait()
            runs[dataset].append(dest.name)
            fake_report(dest, ka.control_config(self.args, dataset, dest.name))
            return SimpleNamespace(returncode=0)

        with patch.object(ab, "git_head", return_value="test"), \
                patch.object(ab.subprocess, "run", side_effect=trainer), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(ka.main(self.opts + ["--full-root", str(self.full)]), 0)
        self.assertEqual(before, snapshot())
        self.assertEqual(runs, {d: list(ka.VARIANTS) for d in ab.DATASETS})
        with (self.out / "knowledge_results.csv").open(encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 12)
        self.assertEqual(sum(r["source"] == "reused" for r in rows), 3)
        self.assertEqual({r["incremental_objective"] for r in rows}, {ab.INCREMENTAL_OBJECTIVE})
        for r in rows:
            self.assertAlmostEqual(float(r["mean_current_new_percent"]),
                                   5.5 if r["dataset"] == "cub200" else 4.5)
        self.assertEqual(len((self.out / "full_vs_ablation.csv").read_text().splitlines()), 10)
        self.assertFalse(any((self.out / d / "full").exists() for d in ab.DATASETS))
