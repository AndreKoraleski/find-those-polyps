"""Supervised ImageNet DeiT III vision transformers of Touvron et al. (2022) and an untrained twin.

The DeiT III networks were trained with labels on ImageNet-1k alone, with the DeiT III recipe, a
strong supervised training of plain vision transformers without distillation. The ViT-B/16 has the
width, depth and heads of the DINOv2 ViT-B/14, so that comparing the two separates the training
method from the architecture, and it was trained on the data of the supervised ResNet-50, so that
comparing those two separates the architecture from the data. The patches are of sixteen pixels
rather than fourteen, so that a 224 pixel input gives a 14 by 14 grid where DINOv2 gives 16 by 16.
The ViT-H alone was released with patches of fourteen pixels, which give the grid of DINOv2.

Weights come from timm, which resamples the position embeddings to the input size, under the
`fb_in1k` tag converted from the official release of facebookresearch/deit. The code and the
weights are released under the Apache License 2.0. The global feature is the class token and the
dense feature the patch tokens, both after the final normalization and before the classifier.
`RandomViT` builds the ViT-B/16 without layer scale and leaves its weights random, as the lower
bound of the vision transformers.
"""

from typing import ClassVar, Literal

import timm
import torch
from timm.models.vision_transformer import VisionTransformer

from find_those_polyps.baselines.dinov2 import TokenEncoder
from find_those_polyps.baselines.resnet import DEFAULT_SIZE, sized
from find_those_polyps.models.encoder import patch_grid

PATCH = 16
"""Side in pixels of the patches of every DeiT III network served here but the ViT-H."""

Size = Literal["small", "medium", "base", "large", "huge"]


class ImageNetViT(TokenEncoder):
    """DeiT III vision transformer trained with labels on ImageNet-1k, with weights from timm.

    The name is `imagenet-deit3-vit<s|m|b|l>16` or `imagenet-deit3-vith14`, followed by the input
    size when it is not 224 pixels.

    Attributes:
        pretrained_on: The ImageNet-1k corpus, so that overlapping tasks are skipped.
        patch: Side in pixels of the patches, sixteen but for the ViT-H.
    """

    pretrained_on = ("imagenet-1k",)
    letters: ClassVar[dict[str, str]] = {
        "small": "s",
        "medium": "m",
        "base": "b",
        "large": "l",
        "huge": "h",
    }
    patches: ClassVar[dict[str, int]] = {"huge": 14}

    def __init__(self, size: Size = "base", image_size: int = DEFAULT_SIZE) -> None:
        """Load the DeiT III weights from timm, downloading them on first use.

        Args:
            size: Width of the network, `base` by default.
            image_size: Side in pixels of the square input, 224 by default.

        Raises:
            ValueError: If the size is unknown or the input side is not a multiple of the patch.
            TypeError: If timm does not build a vision transformer.
        """
        if size not in self.letters:
            raise ValueError(f"unknown DeiT III size {size!r}")
        patch = self.patches.get(size, PATCH)
        if image_size % patch:
            raise ValueError(f"image_size must be a multiple of {patch}, got {image_size}")
        weights = f"deit3_{size}_patch{patch}_224.fb_in1k"
        backbone = timm.create_model(weights, pretrained=True, num_classes=0, img_size=image_size)
        if not isinstance(backbone, VisionTransformer):
            raise TypeError(f"{weights} is not a vision transformer")
        super().__init__(
            backbone,
            name=sized(f"imagenet-deit3-vit{self.letters[size]}{patch}", image_size),
            description=f"Supervised DeiT III ViT on ImageNet-1k, timm weights {weights}.",
            image_size=image_size,
        )
        self.patch = patch

    def postprocess_dense(self, output: torch.Tensor) -> torch.Tensor:
        """Dense feature map of a batch.

        Args:
            output: Tokens returned by `forward`.

        Returns:
            The patch tokens as a map of shape (B, D, S/P, S/P) for patches of P pixels.
        """
        tokens = output[:, self.backbone.num_prefix_tokens :]
        return patch_grid(tokens, self.image_size // self.patch)


class RandomViT(TokenEncoder):
    """Plain ViT-B/16 with frozen random weights drawn from a fixed seed.

    It is the zero of the ViT-B/16 encoders, whose pretraining it lacks, DeiT III, DINO, MAE,
    MoCo v3 and BiomedCLIP on natural or biomedical data, and the endoscopy models continued from
    some of them. The untrained ResNet-50 cannot stand in for it, since convolutions carry an
    inductive bias toward local structure that a transformer lacks. The network is the timm
    `vit_base_patch16_224`, without the layer scale of DeiT III, initialized as timm does, in a
    forked random state so that the global generator is left untouched. The name is
    `random-vitb16` under seed zero and `random-vitb16-s<seed>` otherwise, followed by the input
    size when it is not 224 pixels.

    Attributes:
        pretrained_on: Empty, since the network saw no data.
        patch: Side in pixels of the patches.
    """

    pretrained_on = ()

    def __init__(self, seed: int = 0, image_size: int = DEFAULT_SIZE) -> None:
        """Draw the random weights.

        Args:
            seed: Seed of the initialization, 0 by default.
            image_size: Side in pixels of the square input, 224 by default.

        Raises:
            ValueError: If the input side is not a multiple of the patch.
            TypeError: If timm does not build a vision transformer.
        """
        if image_size % PATCH:
            raise ValueError(f"image_size must be a multiple of {PATCH}, got {image_size}")
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            backbone = timm.create_model(
                "vit_base_patch16_224", pretrained=False, num_classes=0, img_size=image_size
            )
        if not isinstance(backbone, VisionTransformer):
            raise TypeError("vit_base_patch16_224 is not a vision transformer")
        super().__init__(
            backbone,
            name=sized("random-vitb16" if seed == 0 else f"random-vitb16-s{seed}", image_size),
            description=f"Untrained ViT-B/16 with the timm initialization under seed {seed}.",
            image_size=image_size,
        )
        self.patch = PATCH

    def postprocess_dense(self, output: torch.Tensor) -> torch.Tensor:
        """Dense feature map of a batch.

        Args:
            output: Tokens returned by `forward`.

        Returns:
            The patch tokens as a map of shape (B, 768, S/16, S/16).
        """
        tokens = output[:, self.backbone.num_prefix_tokens :]
        return patch_grid(tokens, self.image_size // self.patch)
