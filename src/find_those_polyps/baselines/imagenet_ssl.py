"""Self supervised ImageNet vision transformers, DINO and MAE.

Both networks are ViT-B/16 trained without labels on the images of ImageNet-1k, the ones the
supervised DeiT III ViT-B/16 of `ImageNetViT` learnt from with labels. The architecture and the
images are shared, so comparing the three isolates the supervision: self distillation for the DINO
of Caron et al. (2021), masked image modelling for the MAE of He et al. (2022) and labels for DeiT
III.

Weights come from timm, which resamples the position embeddings to the input size. The DINO
weights, under the `dino` tag, are converted from the official release of facebookresearch/dino
under the Apache License 2.0. The MAE weights, under the `mae` tag, are the pretrained encoder of
facebookresearch/mae without its decoder, released under the CC BY-NC 4.0 licence, which allows
research results. The global feature is the class token and the dense feature the patch tokens,
both after the final normalization, as for every vision transformer of the benchmark.
"""

from typing import ClassVar

import timm
import torch
from timm.models.vision_transformer import VisionTransformer

from find_those_polyps.baselines.deit import PATCH
from find_those_polyps.baselines.dinov2 import TokenEncoder
from find_those_polyps.baselines.resnet import DEFAULT_SIZE, sized
from find_those_polyps.models.encoder import patch_grid


class SelfSupervisedViT(TokenEncoder):
    """ViT-B/16 trained without labels on ImageNet-1k, with weights from timm.

    The name is `imagenet-<method>-vitb16`, followed by the input size when it is not 224 pixels.
    Subclasses set the method and the timm tag.

    Attributes:
        pretrained_on: The ImageNet-1k corpus, so that overlapping tasks are skipped.
        method: Short name of the training method in the encoder name.
        weights: Timm model and tag of the weights.
        summary: Description of the training, completing the encoder description.
    """

    pretrained_on = ("imagenet-1k",)
    method: ClassVar[str]
    weights: ClassVar[str]
    summary: ClassVar[str]

    def __init__(self, image_size: int = DEFAULT_SIZE) -> None:
        """Load the weights from timm, downloading them on first use.

        Args:
            image_size: Side in pixels of the square input, 224 by default.

        Raises:
            ValueError: If the input side is not a multiple of sixteen.
            TypeError: If timm does not build a vision transformer.
        """
        if image_size % PATCH:
            raise ValueError(f"image_size must be a multiple of {PATCH}, got {image_size}")
        backbone = timm.create_model(self.weights, pretrained=True, img_size=image_size)
        if not isinstance(backbone, VisionTransformer):
            raise TypeError(f"{self.weights} is not a vision transformer")
        super().__init__(
            backbone,
            name=sized(f"imagenet-{self.method}-vitb16", image_size),
            description=f"{self.summary} on ImageNet-1k, timm weights {self.weights}.",
            image_size=image_size,
        )

    def postprocess_dense(self, output: torch.Tensor) -> torch.Tensor:
        """Dense feature map of a batch.

        Args:
            output: Tokens returned by `forward`.

        Returns:
            The patch tokens as a map of shape (B, D, S/16, S/16).
        """
        return patch_grid(output[:, self.backbone.num_prefix_tokens :], self.image_size // PATCH)


class DINOViT(SelfSupervisedViT):
    """DINO ViT-B/16 of Caron et al. (2021), self distillation on ImageNet-1k images."""

    method = "dino"
    weights = "vit_base_patch16_224.dino"
    summary = "Self supervised DINO ViT-B/16"


class MAEViT(SelfSupervisedViT):
    """MAE ViT-B/16 of He et al. (2022), masked image modelling on ImageNet-1k images."""

    method = "mae"
    weights = "vit_base_patch16_224.mae"
    summary = "Self supervised masked autoencoder ViT-B/16"
