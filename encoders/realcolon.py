"""ViT-B/14 encoders pretrained by the team on the REAL-Colon training videos (issue 8).

Each one is trained by `polyps-pretrain METHOD --name realcolon-vitb14-METHOD[-scratch]`, either
continuing the DINOv2 weights or from random weights, and read back from the exported file, which
records its name and every corpus its weights have seen. The weights live under the folder named
by `FIND_THOSE_POLYPS_PRETRAINED`, `runs/pretraining` by default, and never enter git. Replicates
with another pretraining seed end in `_seed1`, and the controls continued with the same recipe
and steps on natural images (corpus `natural-control`) end in `_natural`.

Evaluate every task at 224 pixels and the dense tasks at 448:

```bash
E=encoders/realcolon.py
uv run polyps-evaluate $E:dino $E:mae $E:moco
uv run polyps-evaluate $E:dino_448 --tasks "seg/*" "det/*"
```

REAL-Colon is released by Biffi et al. (2024) under CC BY 4.0, and results cite it.
"""

import os
from pathlib import Path

from find_those_polyps.pretraining.encoder import PretrainedViT

ROOT_ENV = "FIND_THOSE_POLYPS_PRETRAINED"
"""Environment variable naming the folder of the trained backbones."""


def _load(method: str, image_size: int = 224, prefix: str = "realcolon") -> PretrainedViT:
    root = Path(os.environ.get(ROOT_ENV, "runs/pretraining"))
    name = f"{prefix}-vitb14-{method}"
    return PretrainedViT(root / name / f"{name}.safetensors", image_size=image_size)


def dino() -> PretrainedViT:
    """DINO continued from DINOv2 on REAL-Colon, at 224 pixels."""
    return _load("dino")


def dino_448() -> PretrainedViT:
    """DINO continued from DINOv2 on REAL-Colon, at 448 pixels."""
    return _load("dino", 448)


def mae() -> PretrainedViT:
    """MAE continued from DINOv2 on REAL-Colon, at 224 pixels."""
    return _load("mae")


def mae_448() -> PretrainedViT:
    """MAE continued from DINOv2 on REAL-Colon, at 448 pixels."""
    return _load("mae", 448)


def moco() -> PretrainedViT:
    """MoCo v3 continued from DINOv2 on REAL-Colon, at 224 pixels."""
    return _load("moco")


def moco_448() -> PretrainedViT:
    """MoCo v3 continued from DINOv2 on REAL-Colon, at 448 pixels."""
    return _load("moco", 448)


def dino_scratch() -> PretrainedViT:
    """DINO from random weights on REAL-Colon, at 224 pixels."""
    return _load("dino-scratch")


def dino_scratch_448() -> PretrainedViT:
    """DINO from random weights on REAL-Colon, at 448 pixels."""
    return _load("dino-scratch", 448)


def mae_scratch() -> PretrainedViT:
    """MAE from random weights on REAL-Colon, at 224 pixels."""
    return _load("mae-scratch")


def mae_scratch_448() -> PretrainedViT:
    """MAE from random weights on REAL-Colon, at 448 pixels."""
    return _load("mae-scratch", 448)


def moco_scratch() -> PretrainedViT:
    """MoCo v3 from random weights on REAL-Colon, at 224 pixels."""
    return _load("moco-scratch")


def moco_scratch_448() -> PretrainedViT:
    """MoCo v3 from random weights on REAL-Colon, at 448 pixels."""
    return _load("moco-scratch", 448)


def dino_seed1() -> PretrainedViT:
    """Second pretraining seed of DINO continued from DINOv2, at 224 pixels."""
    return _load("dino-seed1")


def dino_seed1_448() -> PretrainedViT:
    """Second pretraining seed of DINO continued from DINOv2, at 448 pixels."""
    return _load("dino-seed1", 448)


def mae_seed1() -> PretrainedViT:
    """Second pretraining seed of MAE continued from DINOv2, at 224 pixels."""
    return _load("mae-seed1")


def mae_seed1_448() -> PretrainedViT:
    """Second pretraining seed of MAE continued from DINOv2, at 448 pixels."""
    return _load("mae-seed1", 448)


def moco_seed1() -> PretrainedViT:
    """Second pretraining seed of MoCo v3 continued from DINOv2, at 224 pixels."""
    return _load("moco-seed1")


def moco_seed1_448() -> PretrainedViT:
    """Second pretraining seed of MoCo v3 continued from DINOv2, at 448 pixels."""
    return _load("moco-seed1", 448)


# Control runs: the same recipe and number of steps, continued on generic natural images
# (corpus natural-control: Places365 validation and Imagenette) instead of REAL-Colon, so that a
# gain of the REAL-Colon runs can be told apart from the effect of training longer.


def dino_natural() -> PretrainedViT:
    """Control: DINO continued from DINOv2 on natural images, at 224 pixels."""
    return _load("dino", prefix="natural")


def dino_natural_448() -> PretrainedViT:
    """Control: DINO continued from DINOv2 on natural images, at 448 pixels."""
    return _load("dino", 448, prefix="natural")


def moco_natural() -> PretrainedViT:
    """Control: MoCo v3 continued from DINOv2 on natural images, at 224 pixels."""
    return _load("moco", prefix="natural")


def moco_natural_448() -> PretrainedViT:
    """Control: MoCo v3 continued from DINOv2 on natural images, at 448 pixels."""
    return _load("moco", 448, prefix="natural")
