# Continual VSMR-Prompt for FSCIL

This branch uses **Continual VSMR-Prompt / BCMPC V1.2** as its only supported experiment
entry point. The default and only backbone is a frozen **ImageNet-21K
pretrained ViT-B/16** (224 input resolution, 768-dimensional features).

The architecture consists of:

- One shared visual Prompt and common Q/K/V mapping for image Patch tokens and
  class-memory tokens.
- A Global branch and a Context branch with a configurable number of weighted Spherical
  K-means tokens per class.
- Global-Context cosine-score fusion.
- Base-session optimization followed by Prompt-only incremental adaptation.
- Historical prototype position and Session-level relation constraints.
- Optional BCMPC channel-wise calibration of novel class prototypes.

The backbone is fixed in code. There is no ImageNet-1K selector, scratch
initialization option, or runtime backbone switch. The class-memory size M defaults to 2 and is configurable via
`--continual_num_tokens`. The same M is used in all training stages.

Persistent class memory stores aggregate class-level tokens, not historical
individual image features. See [V1.2 mechanisms and validation](docs/PROMPT_V1_2.md)
for the current attention, fusion, calibration and incremental objectives.
Earlier architecture and protocol notes are in [README_CONTINUAL_VSMR_V2.md](README_CONTINUAL_VSMR_V2.md).
The earlier BCMPC specification is in
[docs/BCMPC_VSMR.md](docs/BCMPC_VSMR.md).

## Run

Set `FSCIL_DATA_ROOT` and, if needed, `FSCIL_INDEX_LIST_ROOT`, then run:

```bash
python -m py_compile train.py models/base/continual_vsmr_adaptation.py models/base/continual_vsmr.py models/base/continual_vsmr_calibration.py models/base/continual_vsmr_calibration_training.py models/base/continual_vsmr_metrics.py models/base/continual_vsmr_model.py models/base/continual_vsmr_trainer.py models/base/vsmr_modules.py
python -m unittest discover -s tests -p 'test_continual_vsmr*.py' -v
python train.py -dataset cub200 --continual_calibration -out Prompt_CUB_M2
python train.py -dataset cifar100 --continual_calibration -out Prompt_CIFAR_M2
python train.py -dataset mini_imagenet --continual_calibration -out Prompt_Mini_M2
```

The entry point exposes only parameters used by Continual VSMR-Prompt V1.2,
the optional BCMPC stage, the FSCIL dataset protocol, and runtime control.

For the thesis candidate, explicitly enable `--continual_calibration`. The
fixed starting protocol is seed=1, Base/Incremental epochs=50/20, M=2,
feature/evaluation batch size=128, and calibration Support/Reference/Query=5/10/15.
The earlier sensitivity runs on `feature/prompt-test` used 10/5 epochs,
feature/evaluation batch size 64, and 5 Query images.
Calibration weights (mean/variance/query/prior) are 1/0.1/1/0.001, and the
historical position/relation weights are 0.1/0.1. EB and additive log-variance
with `epsilon=1e-5` remain unchanged. The baseline remains opt-in-free (no
calibration flag); `python run_script/vsmr_cub200.py` launches that matched
CUB-200 baseline. M=2 retains the multi-centre setting; it is not claimed to
maximize accuracy. The sweep scripts are no longer part of this branch's working tree. For reproducibility, see the [archived sweep revision](https://github.com/ShellyLLL/Prompt-FSCIL/tree/35b391c1ffa9195c212d60abce10d9474522446a/run_script).
The [V1.1 release notes](docs/PROMPT_V1_1.md) describe the previous revision.

## Formal ablation experiments (feature/prompt-test)

```bash
python run_script/prompt_ablation.py --dry-run
python -u run_script/prompt_ablation.py
```

The six variants run sequentially per dataset; miniImageNet uses physical GPU 2,
CIFAR-100 GPU 4, and CUB-200 GPU 0 concurrently. All use official complete
sessions, and only Full Model writes checkpoints. ACC (AA), HM, PD and final
accuracy are written to individual reports and the merged CSV/JSON. See
[ablation instructions](docs/PROMPT_ABLATION.md) for the variant definitions,
log locations, strict validation and single-dataset commands.

## V1.2 knowledge-guided mapping ablation

Use the separate [mapping ablation runner](run_script/prompt_knowledge_ablation.py)
to train three loss variants on each dataset and reuse matching Full results.
Run from the repository root. Replace the example path with the directory
containing the three dataset folders from the module ablation.

```bash
python run_script/prompt_knowledge_ablation.py --dry-run --full-root checkpoint/prompt_ablation/v12_no_loo_seed1
python -u run_script/prompt_knowledge_ablation.py --full-root checkpoint/prompt_ablation/v12_no_loo_seed1
```

Each worker runs the following controls sequentially. The three workers run
concurrently on GPUs 2 (miniImageNet), 4 (CIFAR-100) and 0 (CUB-200).
All nine runs start from S0 and skip checkpoints. The shared calibrator,
support gate, fused scoring, Prompt updates and history penalties remain enabled.

| Variant | Mean direction | Log variance | Query CE | Prior | Prior weight |
|---|---:|---:|---:|---|---:|
| classification_only | 0 | 0 | 1 | none | 0 |
| wo_prototype_statistics | 0 | 0 | 1 | eb | 0.001 |
| wo_eb_prior | 1 | 0.1 | 1 | none | 0 |
| full (read only) | 1 | 0.1 | 1 | eb | 0.001 |

The `none` setting removes both scale and bias regularization. The runner
never schedules Full. It reads the original `<dataset>/full/` reports, checks
the V1.2 settings, sessions, metrics and training logs, and needs no archived
weights. Paired comparisons require Full results trained without LOO. Match
the original seed, epochs, batch size, query shots and data splits.
For example, pass `--query-shots 5` if the original run used 5. An incompatible
explicit reference fails before any GPU work. Without `--full-root`, a unique
prior run under `checkpoint/prompt_ablation/` is detected automatically. Multiple
candidates require an explicit path. With no candidate only controls run.

Results go to a new `checkpoint/prompt_knowledge_ablation/<timestamp>_seed<seed>/`
directory or a new `--out` path. In addition to the usual per-session reports
and `full_vs_ablation.csv`, `knowledge_results.csv` records the incremental
objective, labels reused rows and gives
ACC (AA), HM, PD, first and last accuracy, selected calibration step and
`mean_current_new_percent`. This last metric averages the macro accuracy of
each session's newly introduced classes over S1 through ST, with predictions
made over all classes seen in that session.
