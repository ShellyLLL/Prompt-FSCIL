# Continual VSMR-Prompt for FSCIL

This branch uses **Continual VSMR-Prompt / BCMPC V1.1** as its only supported experiment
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
initialization option, or runtime backbone switch. The class-memory size M defaults to 16 and is configurable via
`--continual_num_tokens`. The same M is used in all training stages.

Persistent class memory stores aggregate class-level tokens, not historical
individual image features. The full protocol and implementation contract are
described in [README_CONTINUAL_VSMR_V2.md](README_CONTINUAL_VSMR_V2.md).
Optional BCMPC calibration is documented in
[docs/BCMPC_VSMR.md](docs/BCMPC_VSMR.md).

## Run

Set `FSCIL_DATA_ROOT` and, if needed, `FSCIL_INDEX_LIST_ROOT`, then run:

```bash
python -m py_compile train.py models/base/continual_vsmr.py models/base/continual_vsmr_calibration.py models/base/continual_vsmr_calibration_training.py models/base/continual_vsmr_metrics.py models/base/continual_vsmr_model.py models/base/continual_vsmr_trainer.py models/base/vsmr_modules.py
python -m unittest discover -s tests -p 'test_continual_vsmr*.py' -v
python run_script/vsmr_cub200.py
```

The entry point exposes only parameters used by Continual VSMR-Prompt V1.1,
the optional BCMPC stage, the FSCIL dataset protocol, and runtime control.

For the thesis candidate, explicitly enable `--continual_calibration`. The
new defaults within calibration are EB and additive log-variance with
`epsilon=1e-5`. The baseline remains opt-in-free (no calibration flag).
See [V1.1 release and validation notes](docs/PROMPT_V1_1.md) for the three
dataset commands, performance changes, and checkpoint compatibility.
