# Optional BCMPC calibration for Continual VSMR

This implementation extends `--method continual_vsmr`, the single shared
Prompt / class-token-memory architecture with a frozen ImageNet-21K
pretrained ViT-B/16. The backbone is fixed and is not selectable at runtime.
It does not use the older VSMR trainer's semantic decomposition or feature
replay mechanisms. Calibration is disabled by default. The existing Base
loss and incremental position/relation losses are unchanged.

## Training and memory lifecycle

1. Train Base VSMR normally and freeze the backbone, Q/K/V, global projection
   and fusion. Store the original Base tokens, Global prototypes and Birth
   prototypes. Calibration never modifies these banks or the Base Prompt.
2. Split Base class IDs into calibrator training and validation pools using a
   local seeded generator. This is a **calibrator-level** class holdout: VSMR's
   Base representation was trained on all Base classes.
3. Estimate `base_mean` only from training-pool class-token weighted means,
   equally weighting classes. Estimate the optional EB prior from training-pool
   image-level Patch means and within-class image variances, not independent
   Patch observations. Validation classes do not contribute to these statistics.
4. Sample training episodes only from the training pool, including pseudo-new
   and pseudo-old classes. Per class, sample disjoint Support / Reference /
   Query image indices (defaults 5 / 10 / 15). Independently cluster new-class
   Support and Reference patches into 16 tokens. Pseudo-old candidates use the
   pooled Support + Reference images and remain uncalibrated. Their Query images
   are disjoint from the candidate construction images.
5. Freeze **every VSMR parameter, including Prompt**. Update only the shared
   channel calibrator. New candidates are calibrated before K/V; query images,
   pseudo-old candidates and Global prototypes remain uncalibrated. The loss is
   weighted mean matching + log token-variance matching + Context-only Query CE
   across both old/new candidates + a weak scale/bias prior. Frozen K/V remains
   differentiable with respect to the calibrated tokens.
6. Select the lowest held-out **Context Query CE**, using identical validation
   episodes at every selection step. Identity initialization is a candidate;
   selected step 0 means the trained candidates did not improve that criterion.
   Restore the selected calibrator and freeze it permanently.
7. At each real session, construct raw novel 16-token prototypes, calibrate only
   those tokens once, and append them with their original cluster weights.
   Global prototypes use unmodified CLS features. Update only the shared Prompt
   with all-seen classification, immutable historical Birth position anchors and
   previous-session old-old relations. Save novel Birth prototypes **after** the
   session's Prompt update. Historical tokens are never recalibrated.
8. Discard all image-level caches after the Base/calibration stage or current
   incremental session. Persistent state contains only model/calibrator weights,
   aggregate statistics, class prototypes, class ID provenance and metrics.

The channel scale is `exp(limit * tanh(u))`; bias is regularized toward zero.
The default prior is identity shrinkage. `--continual_calibration_prior eb`
enables an **EB-inspired weak regularizer**, not an exact posterior estimator.
Its log target is clipped into the attainable interval `[-limit, 0]`.
Token variance measures weighted cluster-centre dispersion; it is not the
complete Patch/image class variance and contains no within-cluster covariance.

## Running paired CUB experiments

Use the same split files, seed, Base epochs, incremental epochs and VSMR options
for both runs. Replace the example data root with the actual prepared dataset.
The following are starting configurations, not tuned accuracy claims.

```bash
# Original single-Prompt VSMR baseline
python train.py --method continual_vsmr -dataset cub200 -dataroot /path/to/data \
  -out VSMR_baseline -seed 1

# BCMPC with identity regularization (opt in)
python train.py --method continual_vsmr -dataset cub200 -dataroot /path/to/data \
  -out BCMPC_identity -seed 1 --continual_calibration

# EB-prior ablation
python train.py --method continual_vsmr -dataset cub200 -dataroot /path/to/data \
  -out BCMPC_eb -seed 1 --continual_calibration --continual_calibration_prior eb
```

`-shot` determines the calibration Support size as well as real incremental K.
Default episode size is 5 new + 5 old classes, with a 20% validation class pool.
Both pools need at least 10 classes. Each participating class needs at least
`shot + reference_shots + query_shots` distinct training images. With defaults,
that is **30 images per class**, which is not guaranteed by every CUB split.
Insufficient data raises an explicit error before Base optimization. Set, for
example, `--continual_calibration_query_shots 14` when the minimum is 29;
do not sample with replacement or use evaluation images to fill the deficit.
Report any protocol changes in experiments.

Other switches use the `--continual_calibration_` prefix: `episodes` (200),
`validation_episodes` (10), `validate_every` (20), `way` (5), `old_way` (5),
`reference_shots` (10), `query_shots` (15), `validation_fraction` (0.2),
`lr` (0.001), `mean_weight` (1), `variance_weight` (0.1), `query_weight` (1),
`prior_weight` (0.001), and `log_scale_limit` (1.5). Set individual loss weights
to zero for ablations. Class holdout selection remains Context Query CE for
all ablations. Hyperparameters must be chosen using Base validation only.

## Diagnostics and checkpoints

`metrics.jsonl` includes training and held-out validation mean/log-variance
errors, raw versus calibrated Context CE/accuracy and fused accuracy, with
separate pseudo-old and pseudo-new Context accuracy. All episodic accuracies
are fractions in [0,1]. The existing session report uses its established
percentage-based AA/PD definitions.

Each real session also logs paired raw/calibrated scores under the same Prompt
before and after its update. These records explicitly say
`data=current_support_only`: they are training Support diagnostics, **not**
independent Query or test accuracy. Full paired runs and held-out evaluation
are still needed to assess cross-session transfer and old-class preservation.
Reference-based moment errors are reported only for Base episodes, where
independent Reference images are legitimately available.

Checkpoint `architecture` remains `ContinualVSMR-Prompt-V1.0` for compatibility;
`method` identifies `BCMPC-VSMR-V1.0` when enabled. `calibration` stores the
frozen transform/buffers, complete calibration configuration, deterministic
class split, selected validation result and IDs calibrated at birth. It stores
no per-image feature replay. The existing public `load_checkpoint()` restores
the transform and class provenance; it does not apply the transform again to
memory. It also reads legacy baseline checkpoints without calibration fields.
An enabled trainer with no fitted/restored calibrator fails before a novel
memory update. Restored calibrators must match the incremental K-shot setting.
There is currently no CLI resume flag; `train()` runs from Base as before.

## Validation scope

Run the new integration tests with:

```bash
python -m unittest discover -s tests -p 'test_continual_vsmr*.py' -v
```

The workflow covers split isolation, frozen gradient boundaries, identical
Base state, two incremental sessions, immutable historical memory and Birth
anchors, and checkpoint restore/corruption rejection. Dummy encoders and
synthetic features verify implementation contracts, not real CUB effectiveness.
No CUB accuracy, AA gain or PD reduction is established by these tests.
