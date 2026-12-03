"""Other sizes of the DINOv2 and DeiT III references, for the sweeps over network size.

The reference encoders take their size and input size as arguments, which the command line cannot
pass, so these factories fix them. Each size is evaluated on every task at 224 pixels and on the
dense tasks at 448 pixels, as the ViT-B are.

```bash
uv run polyps-evaluate encoders/sizes.py:dinov2_s encoders/sizes.py:dinov2_l
uv run polyps-evaluate encoders/sizes.py:dinov2_s_448 encoders/sizes.py:dinov2_l_448 \
    --tasks "seg/*" "det/*"
```

The weights are those of `DINOv2` and `ImageNetViT`, released by Meta under the Apache License 2.0
and served by timm.
"""

from find_those_polyps.baselines import DINOv2, ImageNetViT


def dinov2_s() -> DINOv2:
    """DINOv2 ViT-S/14, named `dinov2-vits14`."""
    return DINOv2("small")


def dinov2_s_448() -> DINOv2:
    """DINOv2 ViT-S/14 for inputs of 448 pixels, named `dinov2-vits14-448`."""
    return DINOv2("small", image_size=448)


def dinov2_l() -> DINOv2:
    """DINOv2 ViT-L/14, named `dinov2-vitl14`."""
    return DINOv2("large")


def dinov2_l_448() -> DINOv2:
    """DINOv2 ViT-L/14 for inputs of 448 pixels, named `dinov2-vitl14-448`."""
    return DINOv2("large", image_size=448)


def dinov2_g() -> DINOv2:
    """DINOv2 ViT-g/14, named `dinov2-vitg14`."""
    return DINOv2("giant")


def dinov2_g_448() -> DINOv2:
    """DINOv2 ViT-g/14 for inputs of 448 pixels, named `dinov2-vitg14-448`."""
    return DINOv2("giant", image_size=448)


def deit3_s() -> ImageNetViT:
    """DeiT III ViT-S/16, named `imagenet-deit3-vits16`."""
    return ImageNetViT("small")


def deit3_s_448() -> ImageNetViT:
    """DeiT III ViT-S/16 for inputs of 448 pixels, named `imagenet-deit3-vits16-448`."""
    return ImageNetViT("small", image_size=448)


def deit3_m() -> ImageNetViT:
    """DeiT III ViT-M/16, named `imagenet-deit3-vitm16`."""
    return ImageNetViT("medium")


def deit3_m_448() -> ImageNetViT:
    """DeiT III ViT-M/16 for inputs of 448 pixels, named `imagenet-deit3-vitm16-448`."""
    return ImageNetViT("medium", image_size=448)


def deit3_l() -> ImageNetViT:
    """DeiT III ViT-L/16, named `imagenet-deit3-vitl16`."""
    return ImageNetViT("large")


def deit3_l_448() -> ImageNetViT:
    """DeiT III ViT-L/16 for inputs of 448 pixels, named `imagenet-deit3-vitl16-448`."""
    return ImageNetViT("large", image_size=448)
