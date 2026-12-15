# Historical Continual VSMR draft — superseded

This file describes an earlier Continual VSMR design and is **not** the
implementation contract for the current branch.

Use [README_CONTINUAL_VSMR_V2.md](../README_CONTINUAL_VSMR_V2.md) as the
canonical architecture and experiment specification. The current
`feature/prompt` implementation uses a frozen ImageNet-21K
ViT-B/16, one shared visual Prompt, Global-Context prototype classification,
a configurable M-token class memory (default 16), Prompt-only incremental adaptation, and
historical prototype position/relation constraints.

Optional BCMPC calibration is specified in
[BCMPC_VSMR.md](BCMPC_VSMR.md).

Do not use the previous multi-component OT/replay description in this
historical draft to configure, implement, or report current experiments.
