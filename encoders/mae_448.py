"""MAE ViT-B/16 at 448 pixels, the resolution of the 448 pixel ResNet-50 references.

The reference encoder takes its input size as an argument, which the command line cannot pass, so
this factory fixes it. A 448 pixel input gives a grid of 28 by 28 patches instead of 14 by 14,
which matters for the dense tasks. Evaluate it on them with
`uv run polyps-evaluate encoders/mae_448.py:build --tasks "seg/*" "det/*"`.

The weights are those of `MAEViT`, released by Meta under CC BY-NC 4.0 and served by timm.
"""

from find_those_polyps.baselines import MAEViT


def build() -> MAEViT:
    """MAE ViT-B/16 for inputs of 448 pixels, named `imagenet-mae-vitb16-448`.

    Returns:
        The encoder, ready to evaluate.
    """
    return MAEViT(image_size=448)
