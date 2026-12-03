"""MoCo v3 ViT-B/16 at 448 pixels, the resolution of the 448 pixel ResNet-50 references.

The reference encoder takes its input size as an argument, which the command line cannot pass, so
this factory fixes it. A 448 pixel input gives a grid of 28 by 28 patches instead of 14 by 14,
which matters for the dense tasks. Evaluate it on them with
`uv run polyps-evaluate encoders/mocov3_448.py:build --tasks "seg/*" "det/*"`.

The weights are those of `MoCoV3ViT`, released by Meta under CC BY-NC 4.0 and downloaded from the
official release.
"""

from find_those_polyps.baselines import MoCoV3ViT


def build() -> MoCoV3ViT:
    """MoCo v3 ViT-B/16 for inputs of 448 pixels, named `imagenet-mocov3-vitb16-448`.

    Returns:
        The encoder, ready to evaluate.
    """
    return MoCoV3ViT(image_size=448)
