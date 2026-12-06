# Continual VSMR: Scratch ResNet protocol

This branch adds a separate no-external-pretraining CNN protocol. The existing
ViT/ImageNet-pretrained path remains the default and is unchanged unless
`--continual_backbone resnet_scratch` is explicitly selected.

## Backbone and native input resolution

| Dataset | Backbone | Input | Feature map | Spatial tokens | Dimension |
|---|---|---:|---:|---:|---:|
| CIFAR-100 | CIFAR ResNet-20 | 32x32 | 8x8x64 | 64 | 64 |
| MiniImageNet | ResNet-18 | 84x84 | 3x3x512 | 9 | 512 |
| CUB-200 | ResNet-18 | 224x224 | 7x7x512 | 49 | 512 |

All backbones are randomly initialized. No ImageNet, CLIP, or other external
pretrained weights are loaded.

## Training stages

1. **Base representation learning:** train the CNN and a temporary Base-class
   linear classifier using only Base training images. The classifier is
   discarded after this stage.
2. **Base VSMR adaptation:** freeze the trained CNN, extract fresh deterministic
   features, construct Global and 16-token Spherical K-means Context memories,
   then train the VSMR Prompt, Q/K/V, Global projection and fusion parameter.
3. **Incremental sessions:** keep the CNN and all VSMR parameters frozen except
   the shared Prompt. Add only K-shot class memories, apply optional BCMPC once
   to novel class tokens, and retain the position/relation constraints.

The Base CNN checkpoint is saved as `scratch_backbone_base.pth` and its state
is embedded in each complete VSMR checkpoint. Base features are always
re-extracted after the CNN has been trained; pre-training caches are never
reused.

## Resolution and preprocessing

- CIFAR-100 stays at 32x32. Base training uses RandomCrop(32, padding=4) and
  horizontal flip. Evaluation uses deterministic 32x32 input.
- MiniImageNet stays at 84x84. Base training uses RandomResizedCrop(84) and
  horizontal flip. Evaluation preserves aspect ratio and center-crops 84.
- CUB-200 uses 224x224. Base training uses RandomResizedCrop(224) and
  horizontal flip. Evaluation preserves aspect ratio and center-crops 224.

ImageNet RGB normalization is used for MiniImageNet/CUB; CIFAR-100 uses the
standard CIFAR-100 channel statistics.

## Commands

Run from repository root. Change data roots to your local paths.

### CIFAR-100

```bash
python train.py --method continual_vsmr --continual_backbone resnet_scratch \
  -dataset cifar100 -dataroot /data/lx/fscil/data \
  --index_list_root /data/lx/fscil/data/index_list \
  -out ScratchResNet_VSMR_CIFAR100_BCMPC -seed 1 \
  --scratch_backbone_epochs 200 --scratch_backbone_lr 0.1 \
  --scratch_backbone_batch_size 128 --scratch_backbone_milestones 100 150 \
  --continual_calibration
```

### MiniImageNet

```bash
python train.py --method continual_vsmr --continual_backbone resnet_scratch \
  -dataset mini_imagenet -dataroot /data/lx/fscil/data \
  --index_list_root /data/lx/fscil/data/index_list \
  -out ScratchResNet_VSMR_MINIIN_BCMPC -seed 1 \
  --scratch_backbone_epochs 100 --scratch_backbone_lr 0.1 \
  --scratch_backbone_batch_size 128 --scratch_backbone_milestones 60 80 \
  --continual_calibration
```

### CUB-200

```bash
python train.py --method continual_vsmr --continual_backbone resnet_scratch \
  -dataset cub200 -dataroot /data/lx/fscil/data \
  --index_list_root /data/lx/fscil/data/index_list \
  -out ScratchResNet_VSMR_CUB200_BCMPC -seed 1 \
  --scratch_backbone_epochs 200 --scratch_backbone_lr 0.01 \
  --scratch_backbone_batch_size 32 --scratch_backbone_milestones 120 170 \
  --continual_calibration
```

The CNN epoch/learning-rate settings above are initial protocol defaults, not
claimed optimal hyperparameters. Report multiple seeds and mean/std. The
ImageNet-pretrained ViT results and this scratch CNN protocol must be reported
as distinct pretraining regimes.
