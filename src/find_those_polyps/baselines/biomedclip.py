"""BiomedCLIP image encoder, the vision tower of the biomedical CLIP of Zhang et al. (2025).

The ViT-B/16 was trained contrastively with a PubMedBERT text encoder on PMC-15M, 15 million
figure and caption pairs from the open access articles of PubMed Central, mostly microscopy,
radiography and histology among many kinds of biomedical image. It is a general biomedical
reference, between the natural images of `ImageNetViT` and `DINOv2` and the endoscopy images of
`GastroNetDINOv2`. PMC-15M documents no image level provenance, so figures of the papers that
released the benchmark datasets may be among its images.

Weights come from the Hugging Face repository of Microsoft at `REVISION`, under the MIT licence,
with use restricted to research by the model card. The repository holds a pickled checkpoint of
open_clip, which is read with `weights_only` so that it cannot run code, and only the timm vision
transformer it wraps is kept, without the text tower and the projection to the joint space. The
global feature is the class token and the dense feature the patch tokens, both after the final
normalization, with patches of sixteen pixels. Images are standardized with the CLIP statistics.
"""

from collections.abc import Mapping
from pathlib import Path

import numpy as np
import timm
import torch
from huggingface_hub import hf_hub_download
from numpy.typing import NDArray
from timm.models.vision_transformer import VisionTransformer, checkpoint_filter_fn

from find_those_polyps.baselines.dinov2 import TokenEncoder
from find_those_polyps.baselines.resnet import DEFAULT_SIZE, sized
from find_those_polyps.models.encoder import patch_grid
from find_those_polyps.models.transforms import normalize, resize

REPO = "microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
"""Hugging Face repository of the weights."""

REVISION = "9f341de24bfb00180f1b847274256e9b65a3a32e"
"""Commit of the repository, pinned so that the weights never change under the same name."""

FILENAME = "open_clip_pytorch_model.bin"
"""Checkpoint of the whole CLIP model in the repository."""

ARCHITECTURE = "vit_base_patch16_224"
"""Timm architecture of the vision tower."""

PATCH = 16
"""Side in pixels of the patches."""

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
"""Channel means of the CLIP preprocessing, used in training."""

CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
"""Channel standard deviations of the CLIP preprocessing, used in training."""

_TRUNK = "visual.trunk."
"""Prefix of the vision transformer in the open_clip checkpoint."""


def trunk_state(checkpoint: Mapping[str, object]) -> dict[str, torch.Tensor]:
    """Weights of the vision transformer under the names of timm.

    Args:
        checkpoint: Content of the open_clip checkpoint.

    Returns:
        Every tensor of the vision tower, without the text tower and the projection.

    Raises:
        KeyError: If the checkpoint holds no vision tower.
    """
    weights = {
        name.removeprefix(_TRUNK): value
        for name, value in checkpoint.items()
        if name.startswith(_TRUNK) and isinstance(value, torch.Tensor)
    }
    if not weights:
        raise KeyError("the checkpoint holds no BiomedCLIP vision tower")
    return weights


def load_backbone(path: Path, image_size: int) -> VisionTransformer:
    """Timm vision transformer holding the checkpoint weights.

    The position embeddings are resampled to the input size by timm. Every weight must come from
    the checkpoint, so that a truncated or foreign file fails here instead of evaluating random
    weights.

    Args:
        path: Open_clip checkpoint of BiomedCLIP.
        image_size: Side in pixels of the square input.

    Returns:
        The network without a classifier.

    Raises:
        TypeError: If timm does not build a vision transformer.
    """
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    network = timm.create_model(ARCHITECTURE, pretrained=False, num_classes=0, img_size=image_size)
    if not isinstance(network, VisionTransformer):
        raise TypeError(f"{ARCHITECTURE} is not a vision transformer")
    network.load_state_dict(checkpoint_filter_fn(trunk_state(checkpoint), network))
    return network


class BiomedCLIP(TokenEncoder):
    """BiomedCLIP ViT-B/16 image encoder, trained on PMC-15M, with weights from Hugging Face.

    The name is `biomedclip-vitb16`, followed by the input size when it is not 224 pixels.

    Attributes:
        pretrained_on: The PMC-15M corpus, which overlaps no registered dataset by record.
    """

    pretrained_on = ("pmc-15m",)

    def __init__(self, image_size: int = DEFAULT_SIZE, weights: str | Path | None = None) -> None:
        """Load the vision tower, downloading the checkpoint on first use.

        Args:
            image_size: Side in pixels of the square input, 224 by default.
            weights: Local open_clip checkpoint, the pinned download when `None`.

        Raises:
            ValueError: If the input side is not a multiple of sixteen.
        """
        if image_size % PATCH:
            raise ValueError(f"image_size must be a multiple of {PATCH}, got {image_size}")
        path = Path(weights or hf_hub_download(REPO, FILENAME, revision=REVISION))
        super().__init__(
            load_backbone(path, image_size),
            name=sized("biomedclip-vitb16", image_size),
            description=f"BiomedCLIP ViT-B/16 image encoder on PMC-15M, {REPO} at {REVISION[:7]}.",
            image_size=image_size,
        )

    def preprocess(self, image: NDArray[np.uint8]) -> torch.Tensor:
        """Resize an RGB image and standardize it with the CLIP statistics.

        Args:
            image: Image of shape (H, W, 3) with values in [0, 255].

        Returns:
            A float tensor of shape (3, `image_size`, `image_size`).
        """
        resized = resize(image, self.image_size, device=self.preprocess_device)
        return normalize(resized, CLIP_MEAN, CLIP_STD)

    def postprocess_dense(self, output: torch.Tensor) -> torch.Tensor:
        """Dense feature map of a batch.

        Args:
            output: Tokens returned by `forward`.

        Returns:
            The patch tokens as a map of shape (B, D, S/16, S/16).
        """
        return patch_grid(output[:, self.backbone.num_prefix_tokens :], self.image_size // PATCH)
