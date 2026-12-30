#!/usr/bin/env python3
"""Run six Prompt-FSCIL module ablations with prototype-bank CE on three GPUs.

No ML imports in this orchestrator. Each training process receives its GPU
visibility BEFORE importing torch. Every variant starts from Base (no resume).
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from datetime import datetime
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
INCREMENTAL_OBJECTIVE = "all_seen_ce_with_rms_history"
# dataset: (physical GPU, number of official sessions, incremental way)
DATASETS = {"mini_imagenet": (2, 9, 5), "cifar100": (4, 9, 5), "cub200": (0, 11, 10)}
# name: (score mode, calibration, Prompt update, two historical penalties)
VARIANTS = {
    "full": ("fused", True, True, True),
    "wo_calibration": ("fused", False, True, True),
    "wo_adaptation": ("fused", True, False, False),
    "wo_global": ("context", True, True, True),
    "global_only": ("global", False, False, False),
    "wo_history": ("fused", True, True, False),
}
FIELDS = ["dataset", "variant", "gpu", "seed", "status", "incremental_objective", "completed_sessions",
          "S0_acc_percent", "final_acc_percent", "ACC_percent", "HM_percent",
          "PD_percentage_points", *(f"S{i}_percent" for i in range(11)),
          "calibrator_selected_step", "run_dir", "console_log", "error"]


def parser_for(variants, description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--dataset", choices=("all", *DATASETS), default="all")
    p.add_argument("--variants", nargs="+", choices=tuple(variants), default=list(variants))
    p.add_argument("--dataroot", type=Path, default=Path(os.environ.get("FSCIL_DATA_ROOT", "/data/lx/fscil/data")))
    p.add_argument("--index-list-root", type=Path, default=os.environ.get("FSCIL_INDEX_LIST_ROOT"))
    p.add_argument("--out", type=Path, help="New result directory; must not already exist.")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--epochs-base", type=int, default=50)
    p.add_argument("--epochs-new", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--query-shots", type=int, default=15,
                   help="Calibrator Query images/class; override explicitly if the dataset lacks disjoint images.")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--dry-run", action="store_true", help="Print resolved commands without using GPUs or creating files.")
    return p


def arguments(argv=None, *, parser=None, experiment="prompt_ablation"):
    p = parser or parser_for(VARIANTS, __doc__)
    args = p.parse_args(argv)
    if min(args.epochs_base, args.epochs_new, args.batch_size, args.query_shots) < 1 or min(args.seed, args.workers) < 0:
        p.error("Epochs, batch size and Query shots must be positive; seed/workers nonnegative.")
    if len(set(args.variants)) != len(args.variants):
        p.error("Variants must be unique.")
    args.dataroot = args.dataroot.expanduser().resolve()
    args.index_list_root = (args.index_list_root or (args.dataroot / "index_list")).expanduser().resolve()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    args.out = (args.out or (ROOT / "checkpoint" / experiment / f"{stamp}_seed{args.seed}")).expanduser().resolve()
    return args


def expected_config(args, dataset, variant):
    gpu, sessions, way = DATASETS[dataset]
    score_mode, calibration, adaptation, history = VARIANTS[variant]
    history_weight = 0.1 if history else 0.0
    return {
        "dataset": dataset, "gpu": str(gpu), "seed": args.seed, "sessions": sessions,
        "incremental_objective": INCREMENTAL_OBJECTIVE,
        "way": way, "shot": 5, "epochs_base": args.epochs_base, "epochs_new": args.epochs_new,
        "continual_num_tokens": 2, "prototype_tokens_per_class": 2,
        "continual_feature_batch_size": args.batch_size, "continual_eval_batch_size": args.batch_size,
        "continual_score_mode": score_mode, "continual_freeze_prompt": not adaptation,
        "continual_skip_checkpoint": variant != "full", "continual_require_cuda": True,
        "calibration_enabled": calibration, "continual_calibration": calibration,
        "continual_calibration_prior": "eb", "continual_calibration_variance_mode": "additive",
        "continual_calibration_reference_shots": 10, "continual_calibration_query_shots": args.query_shots,
        "continual_calibration_old_way": 5, "continual_calibration_episodes": 200,
        "continual_calibration_mean_weight": 1.0, "continual_calibration_variance_weight": 0.1,
        "continual_calibration_query_weight": 1.0, "continual_calibration_prior_weight": 0.001,
        "continual_history_position_weight": history_weight,
        "continual_history_relation_weight": history_weight,
        "backbone_pretrained_weights": "imagenet21k",
    }


def command(args, dataset, variant, dest, *, config=None):
    c = config if config is not None else expected_config(args, dataset, variant)
    cmd = [sys.executable, "-u", str(ROOT / "train.py"), "--method", "continual_vsmr",
           "-dataset", dataset, "-dataroot", str(args.dataroot),
           "--index_list_root", str(args.index_list_root), "-out", str(dest),
           "-gpu", c["gpu"], "-seed", str(args.seed), "-num_workers", str(args.workers),
           "-epochs_base", str(args.epochs_base), "-epochs_new", str(args.epochs_new)]
    # Explicitly fix the protocol and all five studied parameters.
    for key in ("continual_num_tokens", "continual_feature_batch_size", "continual_eval_batch_size",
                "continual_score_mode", "continual_calibration_prior", "continual_calibration_variance_mode",
                "continual_calibration_reference_shots", "continual_calibration_query_shots",
                "continual_calibration_old_way", "continual_calibration_episodes",
                "continual_calibration_mean_weight", "continual_calibration_variance_weight",
                "continual_calibration_query_weight", "continual_calibration_prior_weight",
                "continual_history_position_weight", "continual_history_relation_weight"):
        cmd.extend(["--" + key, str(c[key])])
    cmd.extend(["--continual_calibration_way", str(c["way"]), "--continual_require_cuda"])
    if c["calibration_enabled"]:
        cmd.append("--continual_calibration")
    if c["continual_freeze_prompt"]:
        cmd.append("--continual_freeze_prompt")
    if c["continual_skip_checkpoint"]:
        cmd.append("--continual_skip_checkpoint")
    return cmd


def gpu_env(dataset):
    env = os.environ.copy()
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = str(DATASETS[dataset][0])
    env["PYTHONUNBUFFERED"] = "1"
    return env


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str, allow_nan=False) + "\n",
                    encoding="utf-8")


def write_rows(path, rows):
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def git_head():
    try:
        p = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
        return p.stdout.strip() if p.returncode == 0 else None
    except OSError:
        return None


def calculate_metrics(curve):
    """Input: complete ordered macro Top-1 accuracies in percent."""
    if not curve or any(not math.isfinite(x) or not 0 <= x <= 100 for x in curve):
        raise ValueError("Invalid session accuracy curve.")
    first, last = curve[0], curve[-1]
    return {"S0_acc_percent": first, "final_acc_percent": last,
            "ACC_percent": math.fsum(curve) / len(curve),
            "HM_percent": 2 * first * last / (first + last) if first + last else 0.0,
            "PD_percentage_points": first - last}


def verify_training_log(run_dir, cfg):
    base, incremental, skipped, selected = [], [], [], []
    with (run_dir / "metrics.jsonl").open(encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            stage = item["stage"]
            if stage == "base_train":
                base.append(item["epoch"])
            elif stage == "incremental_train":
                if "support_loo_ce" in item:
                    raise ValueError("Incremental training log contains leave-one-out supervision.")
                bank_ce = item["bank_ce"]
                if not math.isfinite(bank_ce) or item["classification"] != bank_ce:
                    raise ValueError("Incremental classification must equal prototype-bank CE.")
                expected_loss = bank_ce + item["weighted_position"] + item["weighted_relation"]
                if not math.isfinite(expected_loss) or not math.isclose(
                        item["loss"], expected_loss, rel_tol=1e-6, abs_tol=1e-7):
                    raise ValueError("Incremental loss must equal prototype-bank CE plus weighted history penalties.")
                incremental.append((item["session"], item["epoch"]))
            elif stage == "incremental_skipped":
                if item.get("prompt_updates") != 0:
                    raise ValueError("Frozen-Prompt record contains an update.")
                skipped.append(item["session"])
            elif stage == "calibration_selected":
                selected.append(item["selected_step"])
    if base != list(range(1, cfg["epochs_base"] + 1)):
        raise ValueError("Missing or duplicate Base training epochs.")
    sessions = list(range(1, cfg["sessions"]))
    expected = [(s, e) for s in sessions for e in range(1, cfg["epochs_new"] + 1)]
    if cfg["continual_freeze_prompt"]:
        if incremental or skipped != sessions:
            raise ValueError("Frozen-Prompt runs must skip all incremental optimizer updates.")
    elif skipped or incremental != expected:
        raise ValueError("Missing or duplicate incremental optimizer updates.")
    if cfg["calibration_enabled"]:
        if len(selected) != 1 or type(selected[0]) is not int or selected[0] < 0:
            raise ValueError("Missing valid calibration selection record.")
        return selected[0]
    if selected:
        raise ValueError("Unexpected calibration in disabled variant.")
    return None


def summarize(args, dataset, variant, dest, *, config=None, check_weights=True):
    paths = list(dest.rglob("summary.json"))
    if len(paths) != 1:
        raise ValueError(f"Expected one completed trainer summary; got {len(paths)}.")
    path = paths[0]
    run_dir = path.parent
    summary = json.loads(path.read_text(encoding="utf-8"))
    cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    expected = config if config is not None else expected_config(args, dataset, variant)
    for key, value in expected.items():
        if cfg.get(key) != value:
            raise ValueError(f"Effective config mismatch: {key}={cfg.get(key)!r}; expected {value!r}.")
    if summary.get("incremental_objective") != cfg["incremental_objective"]:
        raise ValueError("Summary and trainer config disagree on the incremental objective.")
    if cfg["calibration_enabled"]:
        episode = cfg["calibration_config"]
        if (episode["shots"], episode["reference_shots"], episode["query_shots"], episode["way"]) != (
                5, 10, args.query_shots, expected["way"]):
            raise ValueError("Resolved calibration episode differs from the protocol.")
    if summary["session_ids"] != list(range(expected["sessions"])):
        raise ValueError("Refusing incomplete or unordered official session results.")
    curve = summary["session_class_average_accuracy_percent"]
    if len(curve) != expected["sessions"]:
        raise ValueError("Incorrect number of session accuracies.")
    metrics = calculate_metrics(curve)
    for key in ("ACC_percent", "HM_percent", "PD_percentage_points"):
        if not math.isclose(summary[key], metrics[key], rel_tol=0, abs_tol=1e-6):
            raise ValueError(f"Trainer and independent {key} calculations disagree.")
    if not math.isclose(summary["final_session_accuracy_percent"], metrics["final_acc_percent"], rel_tol=0, abs_tol=1e-6):
        raise ValueError("Final session accuracy mismatch.")
    if not all((run_dir / f).is_file() for f in ("session_metrics.csv", "session_metrics.json", "summary.txt")):
        raise ValueError("Missing session reports.")
    selected_step = verify_training_log(run_dir, cfg)
    weights = list(dest.rglob("*.pth")) if check_weights else []
    if check_weights and variant == "full":
        expected_weights = {"continual_vsmr_base.pth", "continual_vsmr_final.pth",
                            *(f"continual_vsmr_S{s}.pth" for s in range(1, expected["sessions"]))}
        if {p.name for p in weights} != expected_weights or any(p.stat().st_size == 0 for p in weights):
            raise ValueError("Full Model must save its Base, incremental and final checkpoints.")
    elif weights:
        raise ValueError("Unexpected checkpoint in non-Full variant.")
    return dict(metrics, completed_sessions=len(curve), run_dir=str(run_dir),
                incremental_objective=cfg["incremental_objective"],
                calibrator_selected_step=selected_step,
                **{f"S{i}_percent": value for i, value in enumerate(curve)})


def write_gains(path, rows):
    """Report signed differences for runs using the current incremental objective."""
    eligible = [r for r in rows if r["status"] == "complete"
                and r.get("incremental_objective") == INCREMENTAL_OBJECTIVE]
    full = {(r["dataset"], r["seed"]): r for r in eligible if r["variant"] == "full"}
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["dataset", "seed", "control", "AA_gain_pp", "final_acc_gain_pp",
                         "HM_gain_pp", "PD_reduction_pp", "incremental_objective"])
        for row in eligible:
            ref = full.get((row["dataset"], row["seed"]))
            if ref is None or row["variant"] == "full":
                continue
            gains = [ref[k] - row[k] for k in ("ACC_percent", "final_acc_percent", "HM_percent")]
            writer.writerow([row["dataset"], row["seed"], row["variant"], *gains,
                             row["PD_percentage_points"] - ref["PD_percentage_points"],
                             row["incremental_objective"]])
    tmp.replace(path)


def run_dataset(args, dataset, *, configs=None, reference=None):
    gpu = DATASETS[dataset][0]
    ds_dir = args.out / dataset
    ds_dir.mkdir()
    env = gpu_env(dataset)
    rows = [reference] if reference is not None else []
    preflight = ds_dir / "gpu_preflight.log"
    with preflight.open("w", encoding="utf-8") as f:
        check = subprocess.run([sys.executable, "-c",
            "import torch; assert torch.cuda.is_available() and torch.cuda.device_count() == 1, "
            "'Configured GPU unavailable'; print(torch.cuda.get_device_name(0))"],
            cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT)
    for variant in args.variants:
        dest = ds_dir / variant
        dest.mkdir()
        console = dest / "console.log"
        cfg = configs[variant] if configs is not None else expected_config(args, dataset, variant)
        cmd = command(args, dataset, variant, dest, config=cfg)
        save_json(dest / "command.json", {"command": cmd, "physical_gpu": gpu,
                                         "expected_config": cfg})
        row = {"dataset": dataset, "variant": variant, "gpu": gpu, "seed": args.seed,
               "status": "failed", "console_log": str(console)}
        print(f"[GPU{gpu} | {dataset} | {variant}] START", flush=True)
        try:
            with console.open("w", encoding="utf-8") as f:
                f.write(f"CUDA_VISIBLE_DEVICES={gpu}\n{shlex.join(cmd)}\n")
                f.flush()
                if check.returncode:
                    f.write(f"GPU preflight failed; see {preflight}\n")
                    raise RuntimeError(f"GPU {gpu} unavailable (see {preflight}).")
                result = subprocess.run(cmd, cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT)
            if result.returncode:
                raise RuntimeError(f"Trainer exited with code {result.returncode}. See {console}.")
            row.update(summarize(args, dataset, variant, dest, config=cfg))
            row["status"] = "complete"
            print(f"[GPU{gpu} | {dataset} | {variant}] Final Acc={row['final_acc_percent']:.4f}% "
                  f"ACC={row['ACC_percent']:.4f}% HM={row['HM_percent']:.4f}% "
                  f"PD={row['PD_percentage_points']:.4f} pp", flush=True)
        except Exception as exc:
            row["error"] = str(exc)
            print(f"[GPU{gpu} | {dataset} | {variant}] FAILED: {exc}", file=sys.stderr, flush=True)
        rows.append(row)
        save_json(dest / "result.json", row)
        write_rows(ds_dir / "ablation_results.csv", rows)
        write_gains(ds_dir / "full_vs_ablation.csv", rows)
    return rows


def main(argv=None):
    args = arguments(argv)
    return launch(args, VARIANTS)


def launch(args, variants, *, configs=None, references=None):
    """Schedule only args.variants. Optional previously measured rows are read-only."""
    datasets = list(DATASETS) if args.dataset == "all" else [args.dataset]
    if configs is None:
        configs = {d: {v: expected_config(args, d, v) for v in args.variants} for d in datasets}
    references = references or {}
    if args.dry_run:
        for dataset in datasets:
            for variant in args.variants:
                cmd = command(args, dataset, variant, args.out / dataset / variant,
                              config=configs[dataset][variant])
                print(f"CUDA_VISIBLE_DEVICES={DATASETS[dataset][0]} " +
                      shlex.join(cmd))
        return 0
    args.out.mkdir(parents=True, exist_ok=False)
    save_json(args.out / "experiment_config.json",
              {"git_commit": git_head(), "datasets": {d: DATASETS[d] for d in datasets},
               "incremental_objective": INCREMENTAL_OBJECTIVE,
               "variants": {v: variants[v] for v in args.variants},
               "reused_results": {d: r["run_dir"] for d, r in references.items()},
               "arguments": vars(args), "metrics": "all-seen-class macro Top-1 percent; PD in percentage points"})
    print(f"Results: {args.out}", flush=True)
    print(f"Incremental objective: {INCREMENTAL_OBJECTIVE}", flush=True)
    results = {}
    with ThreadPoolExecutor(max_workers=len(datasets)) as pool:
        jobs = {pool.submit(run_dataset, args, d, configs=configs[d],
                            reference=references.get(d)): d for d in datasets}
        for future in as_completed(jobs):
            dataset = jobs[future]
            results[dataset] = future.result()
            rows = [row for d in datasets for row in results.get(d, [])]
            write_rows(args.out / "ablation_results.csv", rows)
            write_gains(args.out / "full_vs_ablation.csv", rows)
            save_json(args.out / "ablation_results.json", rows)
    rows = [row for d in datasets for row in results[d]]
    trained = [r for r in rows if r["variant"] in args.variants]
    print(f"Completed {sum(r['status'] == 'complete' for r in trained)}/{len(trained)} runs. "
          f"Reused {len(references)} results. "
          f"Results: {args.out / 'ablation_results.csv'}", flush=True)
    return 0 if all(row["status"] == "complete" for row in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
