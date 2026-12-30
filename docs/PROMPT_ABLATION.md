# Formal Prompt-FSCIL ablations (feature/prompt-test)

All six variants use the [V1.2 mechanisms](PROMPT_V1_2.md) wherever the
corresponding component is enabled. Each run starts from S0. Keep earlier
results in a separate directory. The launcher explicitly enables calibration
for Full Model.

Prompt-updating variants minimize all-seen prototype-bank cross-entropy plus
the enabled historical penalties. The runner checks this objective against
the trainer configuration, summary and logged loss for each incremental epoch.

| Variant | Global | Context | BCMPC | Incremental Prompt update | Historical penalties |
|---|---|---|---|---|---|
| full | yes | yes | yes | yes | yes |
| wo_calibration | yes | yes | no | yes | yes |
| wo_adaptation | yes | yes | yes | no | no |
| wo_global | no | yes | yes | yes | yes |
| global_only | yes | no | no | no | no |
| wo_history | yes | yes | yes | yes | no |

Each variant is independently trained from S0 with the same seed. Single-branch
score selection applies to Base training, episodic diagnostics, incremental
training (when enabled) and inference, not just evaluation. In single-branch
controls, the unused score has no gradient contribution to classification.
The common model/state layout and inactive prototype-bank bookkeeping are kept
for compatibility; these are accuracy ablations, not compute or memory
compression benchmarks. Global-only is a dependent-module baseline, not an
isolated three-module removal. For frozen Prompt runs no incremental optimizer
is constructed or stepped; calibrated new classes are still incorporated when
calibration is enabled. Historical penalties are both 0 for wo_history; Prompt
still trains with classification.

## Launch on the training server

```bash
git checkout feature/prompt-test
git pull --ff-only origin feature/prompt-test
python run_script/prompt_ablation.py --dry-run
python -u run_script/prompt_ablation.py --out checkpoint/prompt_ablation/v12_no_loo_seed1
```

The output directory must be new. For a background run:

```bash
nohup python -u run_script/prompt_ablation.py --out checkpoint/prompt_ablation/v12_no_loo_seed1 > ablation_v12_no_loo_seed1.log 2>&1 &
```

Run a single dataset or a subset of variants if needed (use a new output
directory for each invocation):

```bash
python -u run_script/prompt_ablation.py --dataset mini_imagenet
python -u run_script/prompt_ablation.py --dataset cifar100
python -u run_script/prompt_ablation.py --dataset cub200
python -u run_script/prompt_ablation.py --dataset cub200 --variants full wo_calibration
```

| Data | Physical GPU | Official sessions |
|---|---:|---|
| miniImageNet | 2 | S0–S8 |
| CIFAR-100 | 4 | S0–S8 |
| CUB-200 | 0 | S0–S10 |

One worker per dataset runs six variants sequentially, so at most three
training processes run simultaneously. GPU visibility is set before torch
imports, verified per worker, and CPU fallback is forbidden. `--dry-run`
prints 18 resolved commands without training or creating files. This assumes
the indicated physical GPUs are available on the server.

Default formal protocol: M=2, seed=1, Base/incremental epochs=50/20, feature/eval
batch=128, Support/Reference/Query=5/10/15, calibration episodes=200 with EB,
additive variance and weights mean/variance/query/prior=1/0.1/1/0.001.
Historical position/relation weights are 0.1/0.1 unless disabled by a variant.
Data root defaults to `/data/lx/fscil/data`, split root to its `index_list`
child; override using `FSCIL_DATA_ROOT`, `FSCIL_INDEX_LIST_ROOT` or
`--dataroot`, `--index-list-root`. The existing Base metadata validation
requires 30 distinct training images per participating class for 5/10/15.
The real split may not satisfy this (notably CUB). If necessary, rerun the
matrix with an explicit uniform `--query-shots 5` (or another feasible value)
and a new output directory; never silently reduce Query or sample with
replacement. Keep the same protocol within each comparison.

## Results and retention

Output layout (default: `checkpoint/prompt_ablation/<timestamp>_seed1/`):

- `experiment_config.json`: Git revision, incremental objective, launch arguments and variant mapping.
- `ablation_results.csv` / `ablation_results.json`: consolidated results,
  updated as dataset workers finish. Failed runs have explicit error/status,
  no invented metrics; process exits nonzero if any run fails.
- `full_vs_ablation.csv` at the root and under each dataset includes completed
  same-seed pairs trained with the current incremental objective.
  AA, final accuracy and HM use Full minus control.
  PD reduction uses control minus Full. All differences are in percentage
  points. Positive values favor Full. Ties and regressions are retained.
- `<dataset>/ablation_results.csv`: incremental per-dataset results.
- `<dataset>/gpu_preflight.log`: GPU availability.
- `<dataset>/<variant>/command.json`, `console.log`, `result.json`.
- Under each variant's trainer run directory: `config.json`,
  `metrics.jsonl`, `session_metrics.csv/json`, `summary.json/txt`, confusion
  CSVs, and calibration diagnostics where applicable.
- Only `full` saves `continual_vsmr_base.pth`, `continual_vsmr_S*.pth`, and
  `continual_vsmr_final.pth`. No checkpoint is written for the five other
  variants, including during training.

All reported accuracies use all-seen-class macro Top-1 accuracy, not sample
accuracy. Let a_t be that accuracy expressed in percent for Session t:

- Final Acc = a_T.
- ACC = AA = sum(a_t) / (T + 1).
- HM = 2 a_0 a_T / (a_0 + a_T); define HM=0 if both are zero.
- PD = a_0 - a_T, in percentage points.

The trainer calculates these after the final evaluation; the launcher
independently recomputes them and rejects disagreement, incomplete sessions,
wrong effective settings, skipped or unexpected optimizer updates,
and wrong checkpoint retention. Each completed run prints Final Acc, ACC,
HM, PD. Full Model checkpoints are available for future analyses.

## Verification

```bash
python -m unittest discover -s tests -p 'test_prompt_ablation_runner.py' -v
python -m unittest discover -s tests -p 'test_continual_vsmr*.py' -v
```

The orchestration tests simulate output files without torch; the synthetic
trainer tests exercise the actual score modes, optimizer gates, calibration,
and checkpoint policy with toy features. A genuine GPU and official datasets
are required for real accuracy and full acceptance.
