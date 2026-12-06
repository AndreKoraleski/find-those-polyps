"""Untrained ViT-B/16 at 448 pixels, the zero of the ViT-B/16 encoders at that resolution.

The reference encoder takes its input size as an argument, which the command line cannot pass, so
this factory fixes it. A 448 pixel input gives a grid of 28 by 28 patches instead of 14 by 14,
which matters for the dense tasks. Evaluate it on them with
`uv run polyps-evaluate encoders/random_vit_448.py:build --tasks "seg/*" "det/*"`.
"""

from find_those_polyps.baselines import RandomViT


def build() -> RandomViT:
    """Untrained ViT-B/16 for inputs of 448 pixels, named `random-vitb16-448`.

    Returns:
        The encoder, ready to evaluate.
    """
    return RandomViT(image_size=448)
