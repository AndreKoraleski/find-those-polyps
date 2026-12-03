"""DINO ResNet-50 at 448 pixels, the resolution of the 448 pixel ResNet-50 references.

The reference encoder takes its input size as an argument, which the command line cannot pass, so
this factory fixes it. A 448 pixel input gives a third stage grid of 28 by 28 cells instead of 14
by 14, which matters for the dense tasks. Evaluate it on them with
`uv run polyps-evaluate encoders/dino_resnet50_448.py:build --tasks "seg/*" "det/*"`.

The weights are those of `DINOResNet50`, released by Meta under Apache 2.0 and downloaded from the
official release.
"""

from find_those_polyps.baselines import DINOResNet50


def build() -> DINOResNet50:
    """DINO ResNet-50 for inputs of 448 pixels, named `imagenet-dino-resnet50-448`.

    Returns:
        The encoder, ready to evaluate.
    """
    return DINOResNet50(image_size=448)
