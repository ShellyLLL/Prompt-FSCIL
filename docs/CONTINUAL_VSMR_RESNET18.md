# Continual VSMR with frozen ResNet-18

Branch: `feature/continual-vsmr-resnet18`, based on
`feature/continual-vsmr-peft` at `9323d9d` (including optional BCMPC).

This branch defaults `--method continual_vsmr` to `--continual_backbone resnet18`.
Use `--continual_backbone vit_b16` to run the existing ViT implementation.
Other methods keep their existing behavior. Backbone selection applies to
Continual VSMR only. The legacy Python `ContinualVSMRViT` import remains an alias;
Python callers omitting the new backbone field retain the old ViT default.

## Backbone, resolutions and feature maps

Production runs load torchvision `ResNet18_Weights.IMAGENET1K_V1`. All backbone
parameters and BatchNorm running statistics stay frozen throughout Base,
calibrator training and incremental sessions. Global features are normalized
spatial means of the final feature map; local tokens are the normalized spatial
vectors of that same map. Both use 512 channels. The classifier head is removed.

| Dataset argument | Input resolution | Stem | Final local grid | Tokens/image |
| --- | --- | --- | --- | --- |
| `cifar100` | 32 x 32 | 7x7 convolution, stride 1, no max-pool | 4 x 4 | 16 |
| `mini_imagenet` | 84 x 84 | 7x7 convolution, stride 1, no max-pool | 11 x 11 | 121 |
| `cub200` | 224 x 224 | Original 7x7 stride-2 convolution + max-pool | 7 x 7 | 49 |

For both small-image datasets the original pretrained convolution **weights**
are retained exactly. Only convolution stride and max-pooling change. This is
an explicitly adapted ImageNet ResNet-18 stem, not a newly initialized 3x3 CIFAR
stem. The reduced downsampling keeps enough spatial information for 16-token
class prototypes, including 1-shot calibration experiments. At 84px the original
stem would produce only 9 local positions per image; the adapted stem produces
121. CUB uses the original downsampling and ImageNet evaluation geometry.

Feature extraction for Base, calibration and current Support, plus test
evaluation, share the same deterministic transform:

- CIFAR-100: resize the short edge to 32, center crop 32.
- miniImageNet: resize the short edge to 96, center crop 84.
- CUB-200: resize the short edge to 256, center crop 224.
- Bilinear interpolation, RGB tensor, ImageNet normalization
  mean `(0.485, 0.456, 0.406)`, std `(0.229, 0.224, 0.225)`.

The Trainer replaces dataset transforms during feature extraction and evaluation,
restoring them afterward. Cached features are learned on these deterministic
views as in the existing frozen-backbone method. Dataset loaders may define
their own default transforms, but those do not control the features consumed
by this Trainer. Inputs are checked against the selected dataset resolution;
ResNet runs do not silently upscale all three datasets to 224.

## Model and memory

Shared Prompt, query/key/value maps and Global projection use 512 dimensions.
Each class still stores 16 weighted spherical-clustering tokens, now `[16,512]`.
BCMPC learns 512 channel scales and 512 offsets, shared across classes/tokens.
Base learning, calibration episodes, once-only novel calibration, Prompt-only
incremental optimization, historical Birth/relationship constraints and fused
classification keep the existing training protocol. See [BCMPC_VSMR.md](BCMPC_VSMR.md).

Checkpoint `backbone` records backbone name, dimension, input resolution, stem,
normalization and crop/interpolation settings. Loading rejects incompatible
backbones/resolutions/preprocessing before restoring memory. Legacy checkpoints
without this field are accepted only for ViT. ResNet checkpoints include frozen
encoder weights and restore with their 512-dimensional calibrator/prototypes.
Output directories contain the selected backbone name; config/session/summary
records also include resolved backbone metadata.

## Commands

Run from the repository root after checking out this branch. Data roots match
the previously supplied layout. Choose the GPU with `-gpu 0` as needed.

```bash
python train.py --method continual_vsmr --continual_backbone resnet18 \
  -dataset cifar100 -dataroot /data/lx/fscil/data \
  --index_list_root /data/lx/fscil/data/index_list \
  -out BCMPC_ResNet18_CIFAR100 -seed 1 --continual_calibration

python train.py --method continual_vsmr --continual_backbone resnet18 \
  -dataset mini_imagenet -dataroot /data/lx/fscil/data \
  --index_list_root /data/lx/fscil/data/index_list \
  -out BCMPC_ResNet18_miniImageNet -seed 1 --continual_calibration

python train.py --method continual_vsmr --continual_backbone resnet18 \
  -dataset cub200 -dataroot /data/lx/fscil/data \
  --index_list_root /data/lx/fscil/data/index_list \
  -out BCMPC_ResNet18_CUB200 -seed 1 --continual_calibration
```

BCMPC defaults to 5 Support / 10 Reference / 15 Query images per Base class.
If a CUB training split has fewer than 30 images in any class, adjust the
Reference/Query counts, e.g. `--continual_calibration_query_shots 14` for 29.
The counts must fit disjoint training images. Keep the same protocol in paired
runs. Remove `--continual_calibration` for the ResNet baseline; add
`--continual_calibration_prior eb` for its empirical-Bayes prior ablation.

The official ResNet weights download on first use. For an offline machine,
provide `--continual_backbone_checkpoint /path/to/resnet18-f37072fd.pth`.
It must be the complete torchvision ResNet-18 state dictionary including `fc`;
loading is strict and the classification head is removed afterward. No random
fallback occurs when a download or local file fails. Use weights with a known
pretraining provenance and record the source. An offline checkpoint changes the
weight source, not the selected resolution or stem policy.

## Validation and interpretation

The new tests use real torchvision ResNet-18 architecture with injected random
weights to avoid downloading data or weights. They check spatial shapes at all
three resolutions, normalization, unchanged convolution tensors, frozen BatchNorm,
strict offline loading, and full image extraction -> Base -> calibration ->
incremental -> evaluation -> checkpoint restore on synthetic images. Existing
ViT and calibration regression tests also run. These tests establish executable
contracts, not accuracy on CUB, CIFAR or miniImageNet.

ResNet-18 is ImageNet-1K pretrained; the retained ViT is ImageNet-21K pretrained.
Report pretraining and stem/input policy when comparing results. Changing the
backbone requires rebuilding Base mappings, calibration and all class memories.
