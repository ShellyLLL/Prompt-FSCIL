# PCAS-Prompt: Visual Semantic FSCIL Research Repository

On `feature/continual-vsmr-resnet18`, `--method continual_vsmr` defaults to frozen
ImageNet-1K ResNet-18 with dataset-specific 32/84/224 inputs for CIFAR-100,
miniImageNet and CUB-200. See [the ResNet-18 protocol and commands](docs/CONTINUAL_VSMR_RESNET18.md).
Select `--continual_backbone vit_b16` for the original Continual VSMR backbone.

The default \`--method vsmr\` is the visual semantic decomposition and prototype
reconstruction method documented in [README_VSMR.md](README_VSMR.md). Other
methods remain selectable as explicit research baselines.

## Continual VSMR-Prompt V1.0

The separate \`--method continual_vsmr\` implementation on
\`feature/continual-vsmr-peft\` uses a frozen ImageNet-21K ViT-B/16, one shared
visual Prompt, common Q/K/V mapping for image and class tokens, Global-Context
prototype classification, 16 weighted Spherical K-means tokens per class,
Prompt-only incremental updates, and historical prototype position/relation
constraints.

Persistent memory is class-level aggregated visual tokens only. It does not
retain or replay historical individual image features.

Optional BCMPC calibration is available with `--method continual_vsmr
--continual_calibration`. It learns a frozen shared channel transform from
class-disjoint Base episodes and calibrates each novel class's tokens once at
birth. See [the BCMPC protocol and run guide](docs/BCMPC_VSMR.md) for independent
Support/Reference/Query splits, validation selection, checkpoints and ablations.
The default run remains the original Continual VSMR baseline.

See [README_CONTINUAL_VSMR_V2.md](README_CONTINUAL_VSMR_V2.md) for the
V1.0 architecture, training protocol, configuration, and mandatory
architecture acceptance gate. Despite the historical filename, the document
describes V1.0 only.

## Run the Continual VSMR implementation

Do not start a real dataset run until the architecture tests pass and code
review confirms the unified implementation.

\`\`\`bash
python -m py_compile train.py models/base/continual_vsmr.py models/base/continual_vsmr_model.py models/base/continual_vsmr_trainer.py
python -m unittest discover -s tests -p 'test_*vsmr*.py' -v
\`\`\`
