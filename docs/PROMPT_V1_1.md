# feature/prompt — BCMPC-VSMR V1.1 release notes

## Provenance and scope

Source snapshot: `feature/continual-vsmr-peft`, ZIP archive comment
`e81f5bdb84b9e37c78f0ab88839cd1b108efd0e2`. The archive does not include
`.git`. Changes were made on a local `feature/prompt` branch created from
an imported snapshot. The actual GitHub branch has not been created or
pushed: the development environment cannot resolve github.com. Apply the
provided Git patch to the original commit in the real repository. The patch
contains only the V1.1 source, tests, CI and documentation changes.

The frozen ImageNet-21K ViT-B/16, Global-Context architecture, shared Prompt,
calibrator parameterization, identity selection candidate and one-time novel
class calibration remain intact. No sample-level replay is introduced.

## Effective configuration

The table reflects the current formal experiment defaults; the historical
acceptance and microbenchmark results below retain their original settings.

| CLI (prefix `--continual_`) | Default | Semantics |
|---|---:|---|
| `num_tokens` | 2 | Same M for Base, episodic calibration, real increments and checkpoint |
| `calibration` | off | Explicit opt-in; no flag runs the unchanged baseline architecture |
| `calibration_prior` | eb | `eb`, `identity`, `none` |
| `calibration_variance_mode` | additive | `log(v + eps)` or legacy `clamp` |
| `calibration_variance_eps` | 1e-5 | Positive, finite FP32-representable epsilon |
| `calibration_way` | auto | Dataset incremental way (explicit integer overrides it) |
| `calibration_old_way` | 5 | Pseudo-old classes |
| `calibration_reference_shots` | 10 | Disjoint Reference images per class |
| `calibration_query_shots` | 15 | Disjoint Query images; change explicitly if insufficient data |
| `calibration_prior_weight` | 0.001 | EB or identity regularizer; `none` forces effective weight zero |

Support shots follow the real dataset protocol. Base metadata is checked
before extraction, and actual Patch capacity checked before Base training.
No automatic reduction, replacement sampling or use of test images. M=1
naturally has zero token variance; a variance-only data objective is rejected.

EB remains a shrinkage-inspired weak prior, not exact Bayesian posterior
inference. Base token mean and image-level EB variance statistics are
separate statistical sources. Additive is the new candidate default, not an
experimentally established accuracy advantage. Retain Clamp and Identity
for controlled ablation; `none` removes scale and bias regularization.

## Runtime changes

- Base FP32 cluster weighted means are reused for the training-pool reference
  center: no redundant clustering of all those classes. Only training-pool
  means enter the calibration statistics.
- Prepare fixed validation episodes once, keep their compact prepared data on
  CPU temporarily, and reuse their immutable cluster statistics/query features.
  With 200 episodes, validation every 20 and 10 validation episodes, preparation
  calls drop from 110 to 10 for identical ways. All 11 validation checkpoints
  still evaluate the current calibrator against the same tasks.
- Calibration query mapping is batched using `continual_feature_batch_size`;
  diagnostics are transferred to CPU in batches to avoid one synchronization
  per scalar. No raw validation Patch cache is added to persistent state.
- During real incremental training, precompute frozen query/class K/V and
  Global features once per Session. Recompute Prompt-dependent attention,
  prototypes and historical losses at every update. Release the temporary
  projections before the final Session state is saved.
- During evaluation, build the Context bank and Global bank once per Session.
  The calibrator is never called on test images. No test feature replay or
  cross-session test cache. Evaluation wall time and images/sec are recorded
  in the JSON/JSONL metrics (includes loading, preprocessing and classification).

The Base full-feature cache and Base full-sample gradient objective are not
changed. For CPU RAM planning, the FP16 30,000-image Patch cache alone is
approximately 8.41 GiB for 196x768 Patch values. High M also increases temporary
K/V memory. Smaller feature/eval batches can reduce GPU peaks. CUB's auto Way
increases its episode size from 5+5 to 10+5, which can offset runtime savings
versus the original default; compare at matched settings.

## Diagnostics and compatibility

`config.json`, checkpoint `experiment_config`, schema 2 and implementation
version `1.1` record the effective settings. The legacy `architecture` and
`method` string identifiers remain unchanged for compatibility; use
`implementation_version` to distinguish releases. Legacy schema 1 preserves
saved prior and fills absent variance settings with `clamp` / `1e-5`. Memory
M mismatch is rejected. Valid FP16 stored tokens/weights are restored exactly,
without renormalization or duplicate calibration. Restoring a Session model
is not equivalent to exact mid-optimizer-step resume; no resume CLI is added.

`calibration_diagnostics.json` and `calibration_channels.csv` contain statistics
of the selected (not merely last) calibrator. JSONL includes raw/calibrated/
reference low-variance ratios, EB prior floor and scale-clipping ratios,
learned scale and bias, raw and weighted losses, and total gradient norms.
`none` may still report descriptive prior distances, but contributes zero
prior loss. Selected step 0 means the identity initialization was retained.

## Acceptance recorded for this delivery

Environment: Python 3.13.5, PyTorch 2.10.0+cpu, torchvision 0.25.0+cpu;
CUDA unavailable; `timm` not installed. Neither real dataset images, split
files nor pretrained model weights were supplied. Native unittest discovery
fails at import of the missing timm-backed factory. No real GPU accuracy,
wall-clock training/inference time or full native CI result is claimed.

- `python -m compileall -q train.py models/base tests`: passed.
- `python run_script/verify_prompt_synthetic.py`: 50/50 passed (36 original,
  14 additional); deliberately isolates the unavailable real ViT factory.
- Six clustering capacities tested: 1, 4, 8, 16, 32, 64; three prior modes
  tested through two real-Session logic transitions on synthetic features.
- Loss and Prompt-gradient equivalence of cached/recomputed mapping tested;
  evaluation test verifies one bank construction per branch and zero
  calibrator calls. Low-variance gradients, EB raw/clipped statistics,
  exact FP16 checkpoint round-trip and invalid settings tested.
- Separate actual V1.0 snapshot generated both EB and Identity Session-1
  checkpoints. V1.1 read both exactly and completed synthetic Session 2.
- Matched CPU calibration microbenchmark (identity + clamp, D=64, 32 patches,
  12 classes, 15 images/class, 3+3 way, M=16, 3 K-means iterations, 20 train
  episodes, 5 fixed validation episodes, validate every 4, 1 CPU thread,
  3 repeats per version): cluster calls 456 -> 231; median wall time about
  0.665 -> 0.469 seconds. Both selected step 4 and identical selected Context
  CE (3.6662878036499023). This measures only a tiny synthetic calibration
  workload, not full ViT training or real GPU throughput. Standalone fit in
  this benchmark did not reuse Base-clustering means (trainer path does).

Required acceptance on the actual training server before formal results:
install the repository's supported timm dependency (CI uses timm 0.6.12),
run native tests, validate each dataset's actual class/Support counts and
run a short GPU smoke experiment. Record real training/evaluation timings
and select hyperparameters on Base validation tasks, not real test results.

```bash
python -m compileall -q train.py models/base tests
python -m unittest discover -s tests -p 'test_continual_vsmr*.py' -v
```

## Three dataset commands

The three conventional FSCIL datasets are CUB-200, CIFAR-100 and miniImageNet.
The formal configuration uses seed=1, Base/Incremental epochs=50/20, M=2,
feature/evaluation batch sizes=128, and 5/10/15 disjoint Support/Reference/Query
images per class. The historical sensitivity runs on `feature/prompt-test`
used 10/5 epochs, batch size 64, and 5 Query images. The formal calibration
protocol needs at least 30 Base training images per participating class. For fair comparisons use identical settings
and splits for the baseline, Identity, None and EB ablations within each dataset.
Auto Way is explicitly resolved below (10, 5, 5).

```bash
export FSCIL_DATA_ROOT=/data/lx/fscil/data
export FSCIL_INDEX_LIST_ROOT="$FSCIL_DATA_ROOT/index_list"
COMMON=(--method continual_vsmr -dataroot "$FSCIL_DATA_ROOT" \
  --index_list_root "$FSCIL_INDEX_LIST_ROOT" -gpu 0 -seed 1 \
  -epochs_base 50 -epochs_new 20 -num_workers 4 \
  --continual_num_tokens 2 --continual_calibration \
  --continual_feature_batch_size 128 --continual_eval_batch_size 128 \
  --continual_calibration_prior eb --continual_calibration_variance_mode additive \
  --continual_calibration_variance_eps 1e-5 \
  --continual_calibration_reference_shots 10 --continual_calibration_query_shots 15 \
  --continual_calibration_old_way 5)
python train.py "${COMMON[@]}" -dataset cub200 --continual_calibration_way 10 -out Prompt_V11_CUB_EB_M2
python train.py "${COMMON[@]}" -dataset cifar100 --continual_calibration_way 5 -out Prompt_V11_CIFAR_EB_M2
python train.py "${COMMON[@]}" -dataset mini_imagenet --continual_calibration_way 5 -out Prompt_V11_Mini_EB_M2
```

For a smoke run append `-epochs_base 2 -epochs_new 1` and
`--continual_calibration_episodes 5 --continual_calibration_validation_episodes 2
--continual_calibration_validate_every 1` (use a distinct output name). It still
runs all Sessions. Repeated options are resolved by argparse using the last
value. The completed M and loss-weight sweep launchers remain on
`feature/prompt-test`; no sweep runner is required on this branch. M=2
retains multi-centre modelling and is not an empirical optimum claim.
