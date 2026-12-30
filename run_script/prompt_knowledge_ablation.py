#!/usr/bin/env python3
"""V1.2 mapping-loss ablations with prototype-bank CE and a read-only Full reference."""
import csv
import json
import math
from pathlib import Path
import sys

if __package__:
    from . import prompt_ablation as runner
else:
    import prompt_ablation as runner


# Only the mapper supervision changes. The support gate and fused query CE
# stay active even for classification_only. No variant changes the trainer.
VARIANTS = {
    "classification_only": {"prototype_statistics": False, "eb_prior": False},
    "wo_prototype_statistics": {"prototype_statistics": False, "eb_prior": True},
    "wo_eb_prior": {"prototype_statistics": True, "eb_prior": False},
}


def control_config(args, dataset, variant):
    flags = VARIANTS[variant]
    cfg = runner.expected_config(args, dataset, "full")
    cfg.update(implementation_version="1.2", continual_skip_checkpoint=True)
    if not flags["prototype_statistics"]:
        cfg.update(continual_calibration_mean_weight=0.0,
                   continual_calibration_variance_weight=0.0)
    if not flags["eb_prior"]:
        cfg.update(continual_calibration_prior="none", continual_calibration_prior_weight=0.0)
    return cfg


def find_full_root(datasets):
    """Do not pick a run based on accuracy or directory order."""
    folder = runner.ROOT / "checkpoint" / "prompt_ablation"

    def uses_current_objective(dest):
        configs = list(dest.rglob("config.json"))
        if len(configs) != 1:
            return False
        cfg = json.loads(configs[0].read_text(encoding="utf-8"))
        return cfg.get("incremental_objective") == runner.INCREMENTAL_OBJECTIVE

    roots = [p for p in folder.glob("*")
             if all(uses_current_objective(p / d / "full") for d in datasets)]
    if len(roots) > 1:
        raise ValueError("Multiple prior experiments found. Select one with --full-root.")
    return roots[0] if roots else None


def load_full(args, dataset):
    dest = args.full_root / dataset / "full"
    expected = runner.expected_config(args, dataset, "full")
    expected["implementation_version"] = "1.2"
    # A machine change or archived checkpoints do not affect reported metrics.
    del expected["gpu"]
    try:
        metrics = runner.summarize(args, dataset, "full", dest, config=expected,
                                   check_weights=False)
    except (ValueError, KeyError, OSError) as exc:
        raise ValueError(f"Cannot reuse Full from {dest}: {exc}") from exc
    cfg = json.loads((Path(metrics["run_dir"]) / "config.json").read_text(encoding="utf-8"))
    print(f"[{dataset}] Reusing Full: {metrics['run_dir']}", file=sys.stderr)
    return dict(metrics, dataset=dataset, variant="full", gpu=cfg["gpu"], seed=args.seed,
                status="complete", console_log=str(dest / "console.log"))


def mean_new_accuracy(row):
    """Mean of S1..ST macro accuracies on the classes introduced at each session."""
    path = Path(row["run_dir"]) / "session_metrics.json"
    records = json.loads(path.read_text(encoding="utf-8"))
    if [s["session"] for s in records] != list(range(row["completed_sessions"])):
        raise ValueError(f"Incomplete or unordered sessions in {path}")
    values = [s["current_new_class_average_accuracy"] for s in records[1:]]
    if not all(isinstance(v, (float, int)) and 0 <= v <= 1 for v in values):
        raise ValueError(f"Invalid new-class accuracies in {path}")
    return 100 * math.fsum(values) / len(values)


def write_table(out):
    rows = json.loads((out / "ablation_results.json").read_text(encoding="utf-8"))
    fields = ["dataset", "variant", "source", "seed", "status", "incremental_objective", "S0_acc_percent",
              "final_acc_percent", "ACC_percent", "HM_percent", "PD_percentage_points",
              "mean_current_new_percent", "calibrator_selected_step"]
    with (out / "knowledge_results.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            row["source"] = "reused" if row["variant"] == "full" else "new_run"
            if row["status"] == "complete":
                row["mean_current_new_percent"] = mean_new_accuracy(row)
            writer.writerow(row)


def main(argv=None):
    parser = runner.parser_for(VARIANTS, __doc__)
    parser.add_argument("--full-root", type=Path,
                        help="Prior result root containing <dataset>/full/ trained without LOO. "
                             "By default look for a unique matching run under checkpoint/prompt_ablation/.")
    args = runner.arguments(argv, parser=parser, experiment="prompt_knowledge_ablation")
    datasets = list(runner.DATASETS) if args.dataset == "all" else [args.dataset]
    configs = {d: {v: control_config(args, d, v) for v in args.variants} for d in datasets}
    references = {}
    try:
        args.full_root = (args.full_root.expanduser().resolve() if args.full_root
                          else find_full_root(datasets))
        if args.full_root:
            references = {d: load_full(args, d) for d in datasets}
            for row in references.values():
                mean_new_accuracy(row)  # Check the archived reports before starting any GPU job.
        else:
            print("No matching Full results trained without LOO. Running controls only. "
                  "Use --full-root to provide a matching reference.", file=sys.stderr)
    except (ValueError, OSError, KeyError) as exc:
        parser.error(str(exc))
    status = runner.launch(args, VARIANTS, configs=configs, references=references)
    if not args.dry_run:
        write_table(args.out)
    return status


if __name__ == "__main__":
    sys.exit(main())
