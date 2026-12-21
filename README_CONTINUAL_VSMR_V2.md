# Continual VSMR-Prompt V1.1

This document specifies the only supported architecture for
`--method continual_vsmr` on `feature/prompt`.

## Architecture

- Frozen ImageNet-21K pretrained ViT-B/16 (768 dimensions, 196 Patch tokens).
- One shared external visual Prompt.
- Shared Q/K/V projections map image Patch tokens and class-memory tokens
  through exactly the same attention operation.
- Global branch: learned CLS projection and one normalized mean prototype
  per class.
- Context branch: M Spherical K-means centres and normalized
  empirical cluster weights per class.
- Global-Context cosine-score fusion with one Base-trained scalar coefficient.
- Incremental optimization updates only the shared Prompt.
- Historical constraints: immutable class-introduction Context prototypes
  (position preservation) and Session-level pairwise cosine-relation
  preservation.
- Persistent memory contains class-level aggregate tokens only. No historical
  individual image features are replayed or retained.

## Mapping and classifier

For Prompt \(P\), query \(Q=W_qP\), image Patch tokens \(X\), and class memory
tokens \(R_c\):

`A(X)=softmax(Q(W_kX)^T/(sqrt(768) tau))`

`z_c(X)=normalize(A(X) W_vX)`

For class tokens, the same mapping adds the log empirical cluster weights to
the attention logits:

`A(R_c,omega_c)=softmax(Q(W_kR_c)^T/(sqrt(768) tau)+log(omega_c))`

The resulting class Context prototype is `mu_c(P)=normalize(A V_c)`.
The Global and Context cosine scores are fused using the Base-learned
`alpha=sigmoid(a)`.

## Base training

1. Extract frozen ViT CLS and Patch features for every Base training image.
2. For each Base class, run deterministic Spherical K-means over all its
   normalized Patch features to obtain M centres and empirical
   cluster weights.
3. Train the shared Prompt, Q/K/V, Global projection, and fusion coefficient.
4. For every query minibatch, compare query features against the complete
   Base class prototype bank and optimize the fused cross-entropy objective.
5. Freeze ViT, Q/K/V, Global projection, and fusion coefficient. Only the
   shared Prompt remains trainable.

The same training images may contribute to prototype construction and
classification supervision. No LOO or dual-view training is used in Base representation optimization.
If BCMPC is enabled, a separate class-disjoint pseudo-incremental calibration
stage follows Base optimization; see [BCMPC](docs/BCMPC_VSMR.md).

## Incremental training

For each real FSCIL Session:

1. Extract only the current K-shot support images.
2. Build one M-token weighted class memory and one Global prototype for
   each newly introduced class.
3. Append those class-level records; do not retain historical image features.
4. Initialize Prompt from the previous Session and freeze every parameter
   except the shared Prompt.
5. Classify current support queries against every seen class.
6. Optimize:

`L_inc = L_cls + lambda_pos L_pos + lambda_rel L_rel`

- `L_pos`: mean cosine distance between current historical class Context
  prototypes and their immutable Birth prototypes.
- `L_rel`: MSE between upper-triangular pairwise cosine relations of current
  historical prototypes and the relation matrix captured at the previous
  Session boundary.

At Session completion, save Birth prototypes for newly admitted classes and
refresh the relation matrix over all classes now seen. Historical Birth
prototypes are never overwritten.

## Inference

The ViT and all learned parameters are frozen. Each test image is mapped by
the same Global and Context branches. It is classified against the Global
prototype bank and the current-Prompt Context prototypes of all seen classes.
No test sample participates in memory construction or optimization.

## Memory and compute

Persistent class memory per class is M x 768 FP16 centre values plus M FP16
weights. Global, Birth, and relation references are also stored at class level.
Base feature caches and current-Session support caches are temporary CPU
tensors and are released after the corresponding stage; they are not included
in persistent checkpoints.

## Configuration

The frozen ImageNet-21K ViT-B/16 backbone is fixed. There is no ImageNet-1K
selector or scratch initialization. Class memory capacity M is configurable
(default 2); changing M requires retraining from Base.

| Option | Default | Meaning |
|---|---:|---|
| `seed` | 1 | Random seed |
| `epochs_base` | 50 | Base training epochs |
| `epochs_new` | 20 | Incremental training epochs per session |
| `continual_num_tokens` | 2 | Weighted prototype centres per class |
| `continual_kmeans_iterations` | 10 | Spherical K-means iterations |
| `continual_prompt_lr` | 1e-4 | Incremental shared-Prompt learning rate |
| `continual_prompt_weight_decay` | 1e-4 | Incremental Prompt weight decay |
| `continual_history_position_weight` | 0.1 | Birth-prototype position constraint |
| `continual_history_relation_weight` | 0.1 | Session-level relation constraint |
| `continual_global_init` | 0.5 | Initial Global score fusion coefficient |
| `continual_feature_batch_size` | 128 | Frozen-feature extraction / Base query batch |
| `continual_eval_batch_size` | 128 | Evaluation batch size |

## Architecture checks (before any real dataset acceptance)

Run:

```bash
python -m py_compile train.py models/base/continual_vsmr.py models/base/continual_vsmr_model.py models/base/continual_vsmr_trainer.py
python -m unittest discover -s tests -p 'test_*vsmr*.py' -v
```

These checks must cover deterministic clustering, class-memory persistence,
shared image/class mapping, loss gradients, exact incremental trainable
parameter scope, synthetic Base-to-Incremental transition, relation-reference
refresh, and checkpoint round-trip.

**Do not run CUB-200 or any other real dataset until every architecture check
passes and the implementation has been reviewed against this specification.**
