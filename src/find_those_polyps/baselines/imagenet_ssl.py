"""Self supervised ImageNet encoders, DINO, MAE and MoCo v3.

Every network here was trained without labels on the images of ImageNet-1k, the ones the supervised
references learnt from with labels. The ViT-B/16 share the architecture and the images of the DeiT
III ViT-B/16 of `ImageNetViT`, so comparing them isolates the supervision: self distillation for the
DINO of Caron et al. (2021), masked image modelling for the MAE of He et al. (2022), contrast
between views for the MoCo v3 of Chen et al. (2021) and labels for DeiT III. The DINO ResNet-50
shares the network and the images of the supervised `ImageNetResNet50` and the method of the
`GastroNetResNet50`, so it separates the effect of self supervision from that of the pretraining
data.

The DINO and MAE ViT come from timm, which resamples the position embeddings to the input size. The
DINO weights, under the `dino` tag, are converted from the official release of facebookresearch/dino
under the Apache License 2.0, as is the DINO ResNet-50, read from that release. The MAE weights,
under the `mae` tag, are the pretrained encoder of facebookresearch/mae without its decoder, and the
MoCo v3 weights the base encoder of the official 300 epoch ViT-B checkpoint of facebookresearch/
moco-v3 without its projector and predictor, both released under the CC BY-NC 4.0 licence, which
allows research results. The fixed sine and cosine position embeddings of MoCo v3 are interpolated
to the input size as timm does for the others. Official checkpoints are downloaded on first use to
the checkpoint folder of torch hub and checked against their SHA-256 digest. For the vision
transformers the global feature is the class token and the dense feature the patch tokens, both
after the final normalization, as for every vision transformer of the benchmark.
"""

from collections.abc import Mapping
from pathlib import Path
from typing import ClassVar

import timm
import torch
from timm.layers.pos_embed import resample_abs_pos_embed
from timm.models.vision_transformer import VisionTransformer

from find_those_polyps.baselines.deit import PATCH
from find_those_polyps.baselines.dinov2 import TokenEncoder
from find_those_polyps.baselines.gastronet_resnet import load_backbone
from find_those_polyps.baselines.resnet import DEFAULT_SIZE, ResNet50Encoder, sized
from find_those_polyps.models.encoder import patch_grid

DINO_RESNET50 = (
    "https://dl.fbaipublicfiles.com/dino/dino_resnet50_pretrain/dino_resnet50_pretrain.pth",
    "156f8c4166a23dc2951ae811e39d76a06269c565932edf647c0187e65cd7aa7c",
)
"""Address and SHA-256 digest of the official DINO ResNet-50 backbone."""

MOCO_V3_VITB = (
    "https://dl.fbaipublicfiles.com/moco-v3/vit-b-300ep/vit-b-300ep.pth.tar",
    "ce29210d552aef90229d78296353c549cdb33955824bb3a659b747baeeadd33c",
)
"""Address and SHA-256 digest of the official 300 epoch MoCo v3 ViT-B checkpoint."""

MOCO_PREFIX = "module.base_encoder."
"""Prefix of the base encoder weights in the MoCo v3 checkpoint."""


def fetch_checkpoint(url: str, digest: str) -> Path:
    """Local copy of an official checkpoint, downloaded on first use.

    Args:
        url: Address of the checkpoint, whose last segment names the local file.
        digest: Expected SHA-256 digest of the file.

    Returns:
        The path of the checkpoint in the checkpoint folder of torch hub.

    Raises:
        RuntimeError: If the downloaded file does not match the digest, in which case it is not
            kept.
    """
    path = Path(torch.hub.get_dir()) / "checkpoints" / url.rsplit("/", 1)[-1]
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(url, str(path), hash_prefix=digest)
    return path


def moco_state(checkpoint: Mapping[str, object]) -> dict[str, torch.Tensor]:
    """Weights of the MoCo v3 base encoder without its projection head.

    Args:
        checkpoint: Content of the checkpoint, holding the weights under `state_dict` with the
            prefix of distributed training, or the bare weights.

    Returns:
        The tensors of the base encoder under the names of timm.

    Raises:
        KeyError: If the checkpoint holds no base encoder.
    """
    nested = checkpoint.get("state_dict")
    state = nested if isinstance(nested, Mapping) else checkpoint
    weights = {
        name.removeprefix(MOCO_PREFIX): value
        for name, value in state.items()
        if name.startswith(MOCO_PREFIX)
        and not name.removeprefix(MOCO_PREFIX).startswith("head.")
        and isinstance(value, torch.Tensor)
    }
    if not weights:
        raise KeyError("the checkpoint holds no MoCo v3 base encoder")
    return weights


class SelfSupervisedViT(TokenEncoder):
    """ViT-B/16 trained without labels on ImageNet-1k.

    The name is `imagenet-<method>-vitb16`, followed by the input size when it is not 224 pixels.
    Subclasses set the method and the weights, read from timm unless `network` is overridden.

    Attributes:
        pretrained_on: The ImageNet-1k corpus, so that overlapping tasks are skipped.
        method: Short name of the training method in the encoder name.
        weights: Timm model and tag of the weights, or the origin of the weights.
        summary: Description of the training, completing the encoder description.
        origin: Kind of source of the weights, in the description.
    """

    pretrained_on = ("imagenet-1k",)
    method: ClassVar[str]
    weights: ClassVar[str]
    summary: ClassVar[str]
    origin: ClassVar[str] = "timm weights"

    def __init__(self, image_size: int = DEFAULT_SIZE) -> None:
        """Load the weights, downloading them on first use.

        Args:
            image_size: Side in pixels of the square input, 224 by default.

        Raises:
            ValueError: If the input side is not a multiple of sixteen.
            TypeError: If the weights do not build a vision transformer.
        """
        if image_size % PATCH:
            raise ValueError(f"image_size must be a multiple of {PATCH}, got {image_size}")
        backbone = self.network(image_size)
        if not isinstance(backbone, VisionTransformer):
            raise TypeError(f"{self.weights} is not a vision transformer")
        super().__init__(
            backbone,
            name=sized(f"imagenet-{self.method}-vitb16", image_size),
            description=f"{self.summary} on ImageNet-1k, {self.origin} {self.weights}.",
            image_size=image_size,
        )

    def network(self, image_size: int) -> torch.nn.Module:
        """Network holding the pretrained weights.

        Args:
            image_size: Side in pixels of the square input.

        Returns:
            The timm network of `weights` built for the input size.
        """
        network: torch.nn.Module = timm.create_model(
            self.weights, pretrained=True, img_size=image_size
        )
        return network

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


class MoCoV3ViT(SelfSupervisedViT):
    """MoCo v3 ViT-B/16 of Chen et al. (2021), contrast between views of ImageNet-1k images."""

    method = "mocov3"
    weights = "vit-b-300ep"
    summary = "Self supervised MoCo v3 ViT-B/16"
    origin = "official checkpoint"

    def network(self, image_size: int) -> torch.nn.Module:
        """Timm ViT-B/16 holding the base encoder of the official checkpoint.

        Every weight of the network must come from the checkpoint with its shape, so that a
        truncated or foreign file fails here instead of evaluating random weights.

        Args:
            image_size: Side in pixels of the square input.

        Returns:
            The network without classifier, its position embeddings resized to the input.
        """
        checkpoint = torch.load(fetch_checkpoint(*MOCO_V3_VITB), map_location="cpu")
        state = moco_state(checkpoint)
        network: torch.nn.Module = timm.create_model(
            "vit_base_patch16_224", pretrained=False, num_classes=0, img_size=image_size
        )
        grid = image_size // PATCH
        state["pos_embed"] = resample_abs_pos_embed(
            state["pos_embed"], new_size=[grid, grid], num_prefix_tokens=1
        )
        network.load_state_dict(state, strict=True)
        return network


class DINOResNet50(ResNet50Encoder):
    """DINO ResNet-50 of Caron et al. (2021), self distillation on ImageNet-1k images.

    The name is `imagenet-dino-resnet50`, followed by the input size when it is not 224 pixels.

    Attributes:
        pretrained_on: The ImageNet-1k corpus, so that overlapping tasks are skipped.
    """

    pretrained_on = ("imagenet-1k",)

    def __init__(self, image_size: int = DEFAULT_SIZE) -> None:
        """Load the official backbone, downloading it on first use.

        Args:
            image_size: Side in pixels of the square input, 224 by default.
        """
        super().__init__(
            load_backbone(fetch_checkpoint(*DINO_RESNET50)),
            name=sized("imagenet-dino-resnet50", image_size),
            description="Self supervised DINO ResNet-50 on ImageNet-1k, official checkpoint.",
            image_size=image_size,
        )
