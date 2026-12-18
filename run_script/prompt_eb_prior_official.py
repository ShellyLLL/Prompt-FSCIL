#!/usr/bin/env python3
"""Sweep BCMPC's Empirical Bayes prior weight at M=2 on the official FSCIL splits.

Defaults match the completed M study (seed 1, base/new epochs 10/5).
The EB prior and BCMPC stay enabled; variance matching uses train.py's default.
The trainer's base-class validation selects its calibrator, including step 0.
This script starts each run at S0; it does not load an earlier checkpoint.
"""
import argparse
import csv
import json
import math
import os
import subprocess
import sys
from pathlib import Path

from prompt_m_official import DATASETS, FIELDS as M_FIELDS, ROOT, command as m_command
from prompt_m_official import git_head, save_json, summarize

M = 2
REFERENCE = 0.001
GRID = (0.0001, 0.0003, REFERENCE, 0.003, 0.01)
FLAG = "--continual_calibration_prior_weight"
VARIANCE_FLAG = "--continual_calibration_variance_weight"
EXPECTED_DEFAULT_VARIANCE = 0.1
DELTA = "AA_delta_vs_prior_weight_0p001_pp"
FIELDS = (*M_FIELDS[:2], "prior_weight", *M_FIELDS[2:], DELTA)


def weight_value(raw):
    value = float(raw)
    if not math.isfinite(value) or value < 0:
        raise argparse.ArgumentTypeError("Weight must be finite and non-negative.")
    return value or 0.0


def command(args, dataset, weight, dest, root=ROOT):
    cmd = m_command(args, dataset, M, dest, root)
    # Let train.py apply its current default, rather than pass a variance override.
    start = cmd.index(VARIANCE_FLAG)
    del cmd[start:start + 2]
    return cmd + [FLAG, str(weight)]


def summarize_run(args, dest, dataset, weight):
    result = summarize(dest, dataset, M)
    trainer_dir = Path(result["run_dir"])
    cfg = json.loads((trainer_dir / "config.json").read_text(encoding="utf-8"))
    expected = {
        "seed": args.seed,
        "epochs_base": args.epochs_base,
        "epochs_new": args.epochs_new,
        "continual_calibration_prior_weight": weight,
        "continual_calibration_variance_weight": EXPECTED_DEFAULT_VARIANCE,
        "continual_calibration_variance_mode": "additive",
        "continual_calibration_prior": "eb",
        "continual_history_position_weight": 0.1,
        "continual_history_relation_weight": 0.1,
    }
    for name, value in expected.items():
        if cfg.get(name) != value:
            raise ValueError(f"Wrong effective {name}: {cfg.get(name)!r}, expected {value!r}.")
    if not (trainer_dir / "session_metrics.csv").is_file():
        raise ValueError("Missing trainer session_metrics.csv.")
    return result


def write_matrix(out, rows):
    baselines = {row["dataset"]: row["AA_percent"] for row in rows
                 if row["status"] == "complete" and row["prior_weight"] == REFERENCE}
    tmp = out / "eb_prior_matrix.csv.tmp"
    with tmp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, FIELDS)
        writer.writeheader()
        for row in rows:
            record = dict(row)
            if row["status"] == "complete" and row["dataset"] in baselines:
                record[DELTA] = row["AA_percent"] - baselines[row["dataset"]]
            writer.writerow(record)
    tmp.replace(out / "eb_prior_matrix.csv")


def run_matrix(args, root=ROOT):
    args.out.mkdir(parents=True, exist_ok=False)
    datasets = tuple(DATASETS) if args.dataset == "all" else (args.dataset,)
    save_json(args.out / "matrix_config.json", {
        "protocol": "official_fscil", "reported_metrics_split": "official_test",
        "git_commit": git_head(root), "M": M, "datasets": datasets,
        "prior_weights": args.weights, "expected_default_variance_weight": EXPECTED_DEFAULT_VARIANCE, "reference_weight_for_AA_delta": REFERENCE,
        "calibration_enabled": True, "calibration_prior": "eb",
        "calibration_variance_mode": "additive", "history_position_weight": 0.1,
        "history_relation_weight": 0.1, "seed": args.seed,
        "epochs_base": args.epochs_base, "epochs_new": args.epochs_new,
        "dataroot": str(args.dataroot), "index_list_root": str(args.index_list_root),
        "gpu": args.gpu, "workers": args.workers, "batch_size": args.batch_size,
        "plan_only": args.plan_only, "resume_from_checkpoint": False,
    })
    jobs = []
    for dataset in datasets:
        for weight in args.weights:
            tag = str(weight).replace(".", "p")
            dest = args.out / dataset / f"M{M:02d}_eb{tag}_seed{args.seed}"
            dest.mkdir(parents=True)
            cmd = command(args, dataset, weight, dest, root)
            save_json(dest / "command.json", cmd)
            jobs.append((dest, cmd, {
                "dataset": dataset, "M": M, "prior_weight": weight, "seed": args.seed,
                "status": "planned", "expected_sessions": DATASETS[dataset][1],
                "console_log": str(dest / "console.log"),
            }))
    rows = [row for _, _, row in jobs]
    write_matrix(args.out, rows)
    if args.plan_only:
        print(f"Saved {len(rows)} commands to {args.out}. No training or data/GPU check.")
        return 0

    for dest, cmd, row in jobs:
        row["status"] = "running"
        write_matrix(args.out, rows)
        print(f"{row['dataset']} M={M} EB prior weight={row['prior_weight']}: {row['console_log']}", flush=True)
        try:
            with (dest / "console.log").open("w", encoding="utf-8") as log:
                rc = subprocess.run(cmd, cwd=root, stdout=log, stderr=subprocess.STDOUT,
                                    env={**os.environ, "PYTHONUNBUFFERED": "1"}).returncode
            row["returncode"] = rc
            if rc != 0:
                raise RuntimeError(f"train.py exited with code {rc}; see console.log.")
            row.update(summarize_run(args, dest, row["dataset"], row["prior_weight"]))
            row["status"] = "complete"
        except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
            row.update(status="failed", error=str(error))
            print(f"  failed: {error}", file=sys.stderr, flush=True)
        save_json(dest / "matrix_result.json", row)
        write_matrix(args.out, rows)
    complete = sum(row["status"] == "complete" for row in rows)
    print(f"Complete: {complete}/{len(rows)}. Summary: {args.out / 'eb_prior_matrix.csv'}")
    return int(complete != len(rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataroot", type=Path, required=True)
    parser.add_argument("--index-list-root", type=Path)
    parser.add_argument("--out", type=Path, required=True, help="New output directory; never overwritten.")
    parser.add_argument("--dataset", choices=("all", *DATASETS), default="all")
    parser.add_argument("--weights", type=weight_value, nargs="+", default=list(GRID),
                        help="Default: 0.0001 0.0003 0.001 0.003 0.01.")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--epochs-base", type=int, default=10)
    parser.add_argument("--epochs-new", type=int, default=5)
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    if len(set(args.weights)) != len(args.weights):
        parser.error("Duplicate weights are not allowed.")
    if min(args.epochs_base, args.epochs_new, args.batch_size) < 1 or min(args.workers, args.seed) < 0:
        parser.error("Epochs and batch size must be positive; seed and workers cannot be negative.")
    args.out = args.out.expanduser().resolve()
    if args.out.exists():
        parser.error(f"Output already exists: {args.out}. Choose a new --out.")
    args.dataroot = args.dataroot.expanduser().resolve()
    args.index_list_root = (args.index_list_root or args.dataroot / "index_list").expanduser().resolve()
    return run_matrix(args)


if __name__ == "__main__":
    sys.exit(main())
