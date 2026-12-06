"""ViT-B/14 encoders pretrained by the team on the REAL-Colon training videos, for issue 8.

Each one continues the DINOv2 ViT-B/14 weights, or starts from random weights, with one of the
recipes of `polyps-pretrain` on the 48 training and validation videos of REAL-Colon at one frame
per second, and is read back from the file it exported, which records its name and every corpus
its weights have seen. DINO runs at batch 128, since batch 256 runs out of memory on an 80 GB
H100, with the learning rate scaled by the recipe. MoCo v3 and MAE run at the batch 256 of their
recipes. Replicates with another pretraining seed end in `_seed1`.

The controls continue DINOv2 with the same recipe and number of steps on natural images, the
corpus `natural-control`, so that a gain on REAL-Colon can be told apart from the effect of
training longer. They are named `natural-vitb14-METHOD`.

The weights live under the folder named by `FIND_THOSE_POLYPS_PRETRAINED`, `runs/pretraining` by
default, and never enter git. They derive from the DINOv2 weights released by Meta under Apache
2.0 and served by timm. REAL-Colon is released by Biffi et al. (2024) under CC BY 4.0, and results
cite it.

```bash
E=encoders/realcolon.py
uv run polyps-evaluate $E:dino $E:mae $E:moco
uv run polyps-evaluate $E:dino_448 --tasks "seg/*" "det/*"
```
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


# Controls continued with the same recipe and number of steps on the natural images of the
# corpus natural-control instead of REAL-Colon.


def dino_natural() -> PretrainedViT:
    """DINO continued from DINOv2 on natural images as a control, at 224 pixels."""
    return _load("dino", prefix="natural")


def dino_natural_448() -> PretrainedViT:
    """DINO continued from DINOv2 on natural images as a control, at 448 pixels."""
    return _load("dino", 448, prefix="natural")


def moco_natural() -> PretrainedViT:
    """MoCo v3 continued from DINOv2 on natural images as a control, at 224 pixels."""
    return _load("moco", prefix="natural")


def moco_natural_448() -> PretrainedViT:
    """MoCo v3 continued from DINOv2 on natural images as a control, at 448 pixels."""
    return _load("moco", 448, prefix="natural")
