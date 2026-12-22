# Prompt-FSCIL V1.2

The frozen ViT-B/16, shared Prompt and Q/K/V, Global and Context branches,
M=2 class memory and Prompt-only incremental optimizer are unchanged. The
changes below apply on `feature/prompt-test`. Use the [six ablations](PROMPT_ABLATION.md)
to measure their effects. Improved test accuracy is a hypothesis.

## Global and Context prototypes

Apply the same attention to image patches and memory centres. With projection
dimension D and temperature tau, logits are `sqrt(D) * cos(q, k) / tau`.
Memory centres also receive the original log cluster mass. Normalizing Q and K
removes their magnitude dependence, which could leave the original attention
almost uniform on small-norm features. Value projections are unchanged.

After Base training, refit the existing Global coefficient alpha using three
seeded draws over all Base training classes. Each draw uses K shots per class
and up to 15 disjoint queries per class, balanced within the draw. Evaluate
the trained alpha and 0.05 through 0.95 in increments of 0.05. Maximize query
Top-1, breaking ties by lower cross-entropy. Keep alpha fixed thereafter.
The Base mapping has seen these classes and images during training. These
are fitting scores, not independent validation results. Single-branch controls
skip the fit. No test data or future incremental classes participate.

## Knowledge-guided calibration

For each class, compute the channel variance v across its K per-image means
of patch features. Compare it with the mean within-class image variance w
from the calibration training classes. Apply the following once per new
Context centre r before inserting it into memory. Operations are channel-wise.

```text
g = v / (v + w + 1e-8)
r_cal = normalize(r + g * ((a - 1) * (r - mu_base) + b))
```

All centres of a class share g. Stable channels allow less correction.
With one support image the variance is zero and this rule leaves normalized
centres unchanged. The Global bank, old centres and query images stay outside
the transform. No historical image features are stored.

The shared scale and bias still use the empirical Bayes prior. Mean matching
uses half the squared distance between normalized weighted mean directions.
The log-variance error is multiplied by the episode mean of summed Reference
variances. Query cross-entropy uses the deployed score mode. The original
coefficient values are retained, but loss magnitudes have changed.

Use fixed validation episodes on Base classes disjoint from the calibration
training pool. Keep a candidate only when its query CE beats the current best
and neither overall nor pseudo-new accuracy is below the identity baseline.
Step 0 remains available. Inspect `calibration_diagnostics.json` for both sets
of validation metrics. `calibration_gate` and `calibration_support_effect` in
`metrics.jsonl` report gates, new prototype displacement and paired scores on
current support images. These are training diagnostics only.

## Continual adaptation in prototype space

When K > 1, average the all-seen bank CE and a leave-one-out CE. For each
support image, use its remaining K-1 same-class images for the positive
prototype, full support for other new classes, and the existing old bank.
This temporary bank of normalized image means does not replace class memory.
For K=1, use only bank CE.

Measure position drift from immutable introduction prototypes by normalized
vector distances. Measure relation drift from the previous session by changes
in pairwise cosines over distinct old-class pairs. Both penalties use
`sqrt(mean(drift^2) + 1e-8) - 1e-4` to preserve small changes and a stable
gradient at zero. Only the shared Prompt is trainable in incremental sessions.
Inspect `bank_ce`, `support_loo_ce`, `prompt_delta_norm`, `prompt_grad_norm`,
`weighted_position`, `weighted_relation` and `memory_update.old_context_shift_l2`.

## Reproduction and interpretation

- New checkpoints record attention mode and aggregate statistics. Older
  checkpoints without these flags retain dot-product attention and the legacy
  affine calibrator at inference. Match the training arguments for continuation.
  Start at S0 for V1.2 results because incremental objectives have changed.
- See `fusion_fit` for alpha before/after refitting. The final `summary.json`
  includes alpha and the selected calibration step.
- Use `full_vs_ablation.csv` for signed effects. Compare Full with
  wo_calibration, wo_adaptation and wo_history, and check both single-branch
  baselines. Global-only also lacks Context-dependent components. This design
  does not independently measure each internal change or prove M=2 beats M=1.
  Compare the previous and current Full runs separately under matched settings.
- Report zero and negative effects. A nonzero gate, a selected step above zero
  or a moving Prompt alone does not demonstrate generalization.
