"""Encoders that swap grids, to test whether the grid explains the lead of DINOv2 on dense tasks.

At 448 pixels the patches of sixteen pixels give a grid of 28 by 28, against 32 by 32 for the
patches of fourteen pixels of DINOv2. At 512 pixels the DINO and DeiT III ViT-B/16 reach the grid
of DINOv2 at 448, and at 392 pixels DINOv2 falls to the grid of the ViT-B/16 at 448. Comparing these
rows with the 448 pixel ones separates the grid from the pretraining. Evaluate them on the dense
tasks only, passing `--tasks "seg/*" "det/*"` to `polyps-evaluate`.

The weights are those of `DINOViT`, `ImageNetViT` and `DINOv2`, served by timm under the Apache
License 2.0.
"""

from find_those_polyps.baselines import DINOv2, DINOViT, ImageNetViT


def dino() -> DINOViT:
    """DINO ViT-B/16 for inputs of 512 pixels, a grid of 32 by 32.

    Returns:
        The encoder, ready to evaluate.
    """
    return DINOViT(image_size=512)


def deit3() -> ImageNetViT:
    """DeiT III ViT-B/16 for inputs of 512 pixels, a grid of 32 by 32.

    Returns:
        The encoder, ready to evaluate.
    """
    return ImageNetViT(image_size=512)


def dinov2() -> DINOv2:
    """DINOv2 ViT-B/14 for inputs of 392 pixels, a grid of 28 by 28.

    Returns:
        The encoder, ready to evaluate.
    """
    return DINOv2(image_size=392)
