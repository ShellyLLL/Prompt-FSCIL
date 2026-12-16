#!/usr/bin/env python3
"""Run the official FSCIL M grid through the existing train.py entry point."""
import argparse
import csv
import json
import math
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASETS = {"cub200": ("CUB_200_2011", 11), "cifar100": ("CIFAR_100", 9),
            "mini_imagenet": ("", 9)}
M_GRID = (2, 4, 8, 16, 32, 64)
FIELDS = ("dataset", "M", "seed", "status", "returncode", "expected_sessions",
          "completed_sessions", "AA_percent", "PD_percentage_points", "S_final_percent",
          "prototype_memory_bytes", "calibrator_selected_step", "elapsed_minutes",
          *(f"S{i}_percent" for i in range(11)), "error", "run_dir", "console_log")


def save_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def git_head(root):
    try:
        result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True)
    except FileNotFoundError:
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def command(args, dataset, m, dest, root=ROOT):
    return [sys.executable, "-u", str(root / "train.py"), "--method", "continual_vsmr",
            "-dataset", dataset, "-dataroot", str(args.dataroot / DATASETS[dataset][0]),
            "--index_list_root", str(args.index_list_root), "-out", str(dest),
            "-gpu", args.gpu, "-seed", str(args.seed), "-num_workers", str(args.workers),
            "-epochs_base", str(args.epochs_base), "-epochs_new", str(args.epochs_new),
            "--continual_feature_batch_size", str(args.batch_size),
            "--continual_eval_batch_size", str(args.batch_size),
            "--continual_num_tokens", str(m), "--continual_calibration",
            "--continual_calibration_prior", "eb", "--continual_calibration_variance_mode", "additive",
            "--continual_calibration_episodes", "200", "--continual_calibration_old_way", "5",
            "--continual_calibration_reference_shots", "10", "--continual_calibration_query_shots", "5",
            "--continual_calibration_variance_weight", "0.1",
            "--continual_history_position_weight", "0.1", "--continual_history_relation_weight", "0.1"]


def summarize(dest, dataset, m):
    expected = DATASETS[dataset][1]
    summaries = list(dest.glob("**/summary.json"))
    if len(summaries) != 1:
        raise ValueError(f"Expected exactly one trainer summary, found {len(summaries)}.")
    path = summaries[0]
    obj = json.loads(path.read_text(encoding="utf-8"))
    config = json.loads((path.parent / "config.json").read_text(encoding="utf-8"))
    if config.get("dataset") != dataset or not config.get("calibration_enabled"):
        raise ValueError("Trainer dataset or calibration setting differs from matrix.")
    if obj.get("prototype_tokens_per_class") != m:
        raise ValueError("Trainer prototype count differs from matrix.")
    if obj.get("session_ids") != list(range(expected)):
        raise ValueError(f"Official run must contain S0 through S{expected - 1}.")
    curve = obj["session_class_average_accuracy_percent"]
    if len(curve) != expected or any(not math.isfinite(x) or not 0 <= x <= 100 for x in curve):
        raise ValueError("Invalid session accuracy curve.")
    aa, pd = sum(curve) / expected, curve[0] - curve[-1]
    if (not math.isclose(obj["AA_percent"], aa, abs_tol=1e-6)
            or not math.isclose(obj["PD_percentage_points"], pd, abs_tol=1e-6)):
        raise ValueError("AA or PD does not match session metrics.")
    step = None
    with (path.parent / "metrics.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            info = json.loads(line)
            if info.get("stage") == "calibration_selected":
                step = info["selected_step"]
    if type(step) is not int or step < 0:
        raise ValueError("Missing valid calibrator selection step in trainer log.")
    return {
        "run_dir": str(path.parent), "completed_sessions": expected,
        "AA_percent": aa, "PD_percentage_points": pd, "S_final_percent": curve[-1],
        "prototype_memory_bytes": obj["prototype_memory_bytes"],
        "calibrator_selected_step": step, "elapsed_minutes": obj["elapsed_minutes"],
        **{f"S{i}_percent": value for i, value in enumerate(curve)},
    }


def write_matrix(out, rows):
    tmp = out / "official_matrix.csv.tmp"
    with tmp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(out / "official_matrix.csv")


def run_matrix(args, root=ROOT):
    args.out.mkdir(parents=True, exist_ok=False)
    datasets = tuple(DATASETS) if args.dataset == "all" else (args.dataset,)
    save_json(args.out / "matrix_config.json", {
        "protocol": "official_fscil", "reported_metrics_split": "official_test",
        "git_commit": git_head(root), "M": args.m, "datasets": datasets,
        "seed": args.seed, "epochs_base": args.epochs_base, "epochs_new": args.epochs_new,
        "dataroot": str(args.dataroot), "index_list_root": str(args.index_list_root),
        "gpu": args.gpu, "workers": args.workers, "batch_size": args.batch_size,
        "calibration_enabled": True, "weights_variance_position_relation": [0.1] * 3,
        "plan_only": args.plan_only,
    })
    jobs = []
    for dataset in datasets:
        for m in args.m:
            dest = args.out / dataset / f"M{m:02d}_seed{args.seed}"
            dest.mkdir(parents=True)
            cmd = command(args, dataset, m, dest, root)
            save_json(dest / "command.json", cmd)
            jobs.append((dest, cmd, {"dataset": dataset, "M": m, "seed": args.seed,
                                   "status": "planned", "expected_sessions": DATASETS[dataset][1],
                                   "console_log": str(dest / "console.log")}))
    rows = [row for _, _, row in jobs]
    write_matrix(args.out, rows)
    if args.plan_only:
        print(f"Saved {len(rows)} official commands to {args.out}; no datasets or GPU checked.")
        return 0
    for dest, cmd, row in jobs:
        row["status"] = "running"
        write_matrix(args.out, rows)
        print(f"{row['dataset']} M={row['M']}: {row['console_log']}", flush=True)
        try:
            with (dest / "console.log").open("w", encoding="utf-8") as log:
                rc = subprocess.run(cmd, cwd=root, stdout=log, stderr=subprocess.STDOUT,
                                    env={**os.environ, "PYTHONUNBUFFERED": "1"}).returncode
            row["returncode"] = rc
            if rc:
                raise RuntimeError(f"train.py exited with code {rc}; see console.log.")
            row.update(summarize(dest, row["dataset"], row["M"]))
            row["status"] = "complete"
        except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
            row.update(status="failed", error=str(error))
            print(f"  failed: {error}", file=sys.stderr, flush=True)
        save_json(dest / "matrix_result.json", row)
        write_matrix(args.out, rows)
    complete = sum(row["status"] == "complete" for row in rows)
    print(f"Complete: {complete}/{len(rows)}. Summary: {args.out / 'official_matrix.csv'}")
    return int(complete != len(rows))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataroot", type=Path, required=True)
    p.add_argument("--index-list-root", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--dataset", choices=("all", *DATASETS), default="all")
    p.add_argument("--m", type=int, choices=M_GRID, nargs="+", default=list(M_GRID))
    p.add_argument("--epochs-base", type=int, default=20)
    p.add_argument("--epochs-new", type=int, default=10)
    p.add_argument("--gpu", default="0")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--plan-only", action="store_true", help="Print/save commands only; no preflight or training.")
    args = p.parse_args()
    if len(set(args.m)) != len(args.m):
        p.error("Duplicate M values are not allowed.")
    if min(args.epochs_base, args.epochs_new, args.batch_size) < 1 or min(args.seed, args.workers) < 0:
        p.error("Epochs and batch size must be positive; seed and workers cannot be negative.")
    args.dataroot = args.dataroot.expanduser().resolve()
    args.index_list_root = (args.index_list_root or args.dataroot / "index_list").expanduser().resolve()
    args.out = args.out.expanduser().resolve()
    return run_matrix(args)


if __name__ == "__main__":
    sys.exit(main())
