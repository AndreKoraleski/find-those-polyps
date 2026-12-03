"""BiomedCLIP ViT-B/16 at 448 pixels, the resolution of the other 448 pixel references.

The reference encoder takes its input size as an argument, which the command line cannot pass, so
this factory fixes it. A 448 pixel input gives a grid of 28 by 28 patches instead of 14 by 14,
which matters for the dense tasks. Evaluate it on them with
`uv run polyps-evaluate encoders/biomedclip_448.py:build --tasks "seg/*" "det/*"`.

The weights are those of `BiomedCLIP`, released by Microsoft under the MIT licence for research.
"""

from find_those_polyps.baselines import BiomedCLIP


def build() -> BiomedCLIP:
    """BiomedCLIP ViT-B/16 for inputs of 448 pixels, named `biomedclip-vitb16-448`.

    Returns:
        The encoder, ready to evaluate.
    """
    return BiomedCLIP(image_size=448)
