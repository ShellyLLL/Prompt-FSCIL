import csv
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "run_script" / "prompt_m_official.py"
SPEC = importlib.util.spec_from_file_location("prompt_m_official", SCRIPT)
official = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(official)

# Exercise the runner's subprocess & report contract without datasets or PyTorch.
STUB = """
import argparse, json
from pathlib import Path
p = argparse.ArgumentParser()
for x in ['-dataset','-dataroot','--index_list_root','-out','-seed','-epochs_base','-epochs_new','--continual_num_tokens']:
    p.add_argument(x, required=True)
p.add_argument('--continual_calibration', action='store_true')
a, rest = p.parse_known_args()
out = Path(a.out) / a.dataset / 'trainer'
out.mkdir(parents=True)
m = int(a.continual_num_tokens)
assert a.epochs_base == '20' and a.epochs_new == '10'
assert a.continual_calibration
print('trainer console output')
s = 11 if a.dataset == 'cub200' else 9
if m == 4: s = 3  # Simulate a success exit with an incomplete curve.
(out / 'summary.json').write_text(json.dumps(dict(prototype_tokens_per_class=m,
    session_ids=list(range(s)), session_class_average_accuracy_percent=[90] * s,
    AA_percent=90, PD_percentage_points=0, prototype_memory_bytes=m, elapsed_minutes=.1)))
(out / 'config.json').write_text(json.dumps(dict(dataset=a.dataset, calibration_enabled=True)))
(out / 'metrics.jsonl').write_text(json.dumps(dict(stage='calibration_selected', selected_step=0)) + '\\n')
"""


class OfficialMatrixTests(unittest.TestCase):
    def test_plan_eighteen_official_commands(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            out = root / "grid"
            p = subprocess.run([sys.executable, str(SCRIPT), "--dataroot", str(root / "data"),
                                "--out", str(out), "--plan-only"], capture_output=True, text=True)
            self.assertEqual(p.returncode, 0, p.stderr)
            with (out / "official_matrix.csv").open() as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(len(rows), 18)
            for name, (folder, sessions) in official.DATASETS.items():
                batch = [r for r in rows if r["dataset"] == name]
                self.assertEqual([int(r["M"]) for r in batch], list(official.M_GRID))
                for row in batch:
                    run = Path(row["console_log"]).parent
                    cmd = json.loads((run / "command.json").read_text())
                    for flag, value in {"-dataset": name, "-epochs_base": "20", "-epochs_new": "10",
                                        "-dataroot": str(root / "data" / folder),
                                        "--index_list_root": str(root / "data" / "index_list")}.items():
                        self.assertEqual(cmd[cmd.index(flag) + 1], value)
                    self.assertEqual(row["expected_sessions"], str(sessions))
                    self.assertEqual(row["status"], "planned")
                    self.assertFalse((run / "console.log").exists())

    def test_subprocess_and_reject_incomplete_summary(self):
        from argparse import Namespace
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "train.py").write_text(STUB)
            args = Namespace(dataroot=root, index_list_root=root / "index_list", out=root / "out",
                             dataset="all", m=[2, 4], seed=1, gpu="0", epochs_base=20,
                             epochs_new=10, batch_size=64, workers=0, plan_only=False)
            self.assertEqual(official.run_matrix(args, root=root), 1)
            with (args.out / "official_matrix.csv").open() as file:
                rows = list(csv.DictReader(file))
            for row in rows:
                self.assertIn("trainer console output", Path(row["console_log"]).read_text())
                if row["M"] == "2":
                    self.assertEqual(row["status"], "complete")
                    self.assertEqual(row["completed_sessions"], row["expected_sessions"])
                    self.assertEqual(row["calibrator_selected_step"], "0")
                    self.assertEqual(row["S_final_percent"], "90")
                else:
                    self.assertEqual(row["status"], "failed")
                    self.assertIn("Official run must contain", row["error"])


if __name__ == "__main__":
    unittest.main()
