"""Endo-FM of Wang et al. (2023), a video transformer of endoscopy, run on single frames.

Endo-FM is a TimeSformer ViT-B/16 with divided space and time attention, trained with the video self
distillation of SVT on 5 M frames of endoscopy video, starting from SVT on Kinetics-400, itself from
ImageNet-1k DINO. The weights are the `endo_fm.pth` of https://github.com/med-air/Endo-FM, whose
code is under the Apache License 2.0 and whose weights state no other licence. `convert` keeps the
backbone of the teacher, without the DINO head and the training state, as plain tensors. Run it
once. The factories read it from `weights/` under the data root, which is `data` unless
`FIND_THOSE_POLYPS_DATA` names another, as in the commands below.

```bash
uv run python encoders/endofm.py endo_fm.pth data/weights/endofm-vitb16.safetensors
uv run polyps-evaluate encoders/endofm.py:build
uv run polyps-evaluate encoders/endofm.py:build_448 --tasks "seg/*" "det/*"
```

A frame is fed as a clip of one frame. The time embedding of the first frame is then added to every
patch token, and the temporal attention of each block, over a single key, reduces to a residual on
each patch token through its value and output projections and `temporal_fc`. Both are kept, so the
network is the released one on a clip of length one. Images are standardized with the mean 0.45 and
standard deviation 0.225 of the release. The global feature is the class token and the dense
feature the patch tokens, both after the final normalization.

The pretraining clips include the HyperKvasir videos and Kvasir-Capsule, so their tasks are
skipped, together with the datasets documented to overlap them.
"""

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from numpy.core.multiarray import scalar
from numpy.typing import NDArray
from safetensors.torch import load_file, save_file
from timm.layers.attention import Attention
from timm.layers.pos_embed import resample_abs_pos_embed
from timm.models.vision_transformer import Block, VisionTransformer
from torch import nn

from find_those_polyps.baselines import TokenEncoder
from find_those_polyps.data.paths import default_data_root
from find_those_polyps.models.encoder import patch_grid
from find_those_polyps.models.transforms import normalize, resize

PATCH = 16
"""Side in pixels of the patches."""

TRAINED_SIZE = 224
"""Input side of the released position embeddings."""

MEAN = (0.45, 0.45, 0.45)
"""Mean of each channel used by the release."""

STD = (0.225, 0.225, 0.225)
"""Standard deviation of each channel used by the release."""

WEIGHTS = "endofm-vitb16.safetensors"
"""File name of the converted weights under `weights/` of the data root."""

PREFIX = "backbone."
"""Prefix of the backbone weights in the teacher of the release."""


class FrameBlock(Block):
    """Timm block preceded by the temporal branch of TimeSformer on a clip of one frame.

    Attributes:
        temporal_norm1: Normalization before the temporal attention.
        temporal_attn: Temporal attention, over the single frame of the clip.
        temporal_fc: Projection of the temporal residual.
    """

    def __init__(self, dim: int, num_heads: int, **kwargs: Any) -> None:
        """Build the block and its temporal branch.

        Args:
            dim: Width of the tokens.
            num_heads: Number of attention heads.
            **kwargs: Other arguments of the timm block.
        """
        super().__init__(dim, num_heads, **kwargs)
        self.temporal_norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.temporal_attn = Attention(dim, num_heads=num_heads, qkv_bias=True)
        self.temporal_fc = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        """Add the temporal residual to the patch tokens, then run the timm block.

        Args:
            x: Tokens of shape (B, 1 + N, D), the class token first.
            *args: Other arguments of the timm block.
            **kwargs: Other keyword arguments of the timm block.

        Returns:
            The tokens of shape (B, 1 + N, D).
        """
        patches = x[:, 1:]
        batch, count, width = patches.shape
        frames = self.temporal_norm1(patches).reshape(batch * count, 1, width)
        residual = self.temporal_fc(self.temporal_attn(frames).reshape(batch, count, width))
        x = torch.cat([x[:, :1], patches + residual], dim=1)
        out: torch.Tensor = super().forward(x, *args, **kwargs)
        return out


def network(image_size: int = TRAINED_SIZE) -> VisionTransformer:
    """Untrained single frame Endo-FM.

    Args:
        image_size: Side in pixels of the square input.

    Returns:
        The network without a classifier.
    """
    return VisionTransformer(
        img_size=image_size,
        patch_size=PATCH,
        embed_dim=768,
        depth=12,
        num_heads=12,
        num_classes=0,
        block_fn=FrameBlock,
    )


def convert(source: Path) -> dict[str, torch.Tensor]:
    """Backbone weights of the teacher of the release checkpoint.

    Args:
        source: The `endo_fm.pth` of the release, read without running pickled code.

    Returns:
        The tensors of the backbone, with the time embedding of the eight training frames.
    """
    allowed: list[Any] = [argparse.Namespace, (scalar, "numpy.core.multiarray.scalar"), np.dtype]
    allowed += [type(np.dtype(kind)) for kind in ("float64", "float32", "int64", "int32", "bool")]
    with torch.serialization.safe_globals(allowed):
        checkpoint = torch.load(source, map_location="cpu", weights_only=True)
    return {
        name.removeprefix(PREFIX): value.contiguous()
        for name, value in checkpoint["teacher"].items()
        if name.startswith(PREFIX)
    }


class EndoFM(TokenEncoder):
    """Endo-FM on single frames, read from weights converted by `convert`.

    The name is `endofm-vitb16`, followed by the input size when it is not 224 pixels.

    Attributes:
        pretrained_on: The video collections of the pretraining and those of its initialization.
    """

    pretrained_on = (
        "hyperkvasir-videos",
        "kvasir-capsule",
        "kvasir-capsule-unlabeled",
        "colonoscopic",
        "sun",
        "ldpolypvideo",
        "cholectriplet",
        "endofm-renji",
        "kinetics-400",
        "imagenet-1k",
    )

    def __init__(self, image_size: int = TRAINED_SIZE, weights: str | Path | None = None) -> None:
        """Load converted weights, folding the first time embedding into the positions.

        Args:
            image_size: Side in pixels of the square input, 224 by default.
            weights: Converted weights, `weights/endofm-vitb16.safetensors` under the data root
                when `None`.

        Raises:
            ValueError: If the input side is not a multiple of sixteen.
            FileNotFoundError: If the weights were not converted.
        """
        if image_size % PATCH:
            raise ValueError(f"image_size must be a multiple of {PATCH}, got {image_size}")
        path = Path(weights) if weights is not None else default_data_root() / "weights" / WEIGHTS
        if not path.is_file():
            raise FileNotFoundError(
                f"missing Endo-FM weights {path}, convert the release checkpoint with "
                f"`uv run python encoders/endofm.py endo_fm.pth {path}`"
            )
        state = load_file(path)
        side = image_size // PATCH
        positions = resample_abs_pos_embed(
            state["pos_embed"], new_size=[side, side], num_prefix_tokens=1
        )
        positions[:, 1:] += state.pop("time_embed")[:, :1]
        state["pos_embed"] = positions
        backbone = network(image_size)
        backbone.load_state_dict(state)
        super().__init__(
            backbone,
            name="endofm-vitb16" + ("" if image_size == TRAINED_SIZE else f"-{image_size}"),
            description="Endo-FM video ViT-B/16 on endoscopy video, run on single frames.",
            image_size=image_size,
        )

    def preprocess(self, image: NDArray[np.uint8]) -> torch.Tensor:
        """Resize an RGB image and standardize it with the statistics of the release.

        Args:
            image: Image of shape (H, W, 3) with values in [0, 255].

        Returns:
            A float tensor of shape (3, `image_size`, `image_size`).
        """
        return normalize(resize(image, self.image_size, device=self.preprocess_device), MEAN, STD)

    def postprocess_dense(self, output: torch.Tensor) -> torch.Tensor:
        """Dense feature map of a batch.

        Args:
            output: Tokens returned by `forward`.

        Returns:
            The patch tokens as a map of shape (B, D, S/16, S/16).
        """
        return patch_grid(output[:, self.backbone.num_prefix_tokens :], self.image_size // PATCH)


def build() -> EndoFM:
    """Endo-FM at 224 pixels, named `endofm-vitb16`.

    Returns:
        The encoder, ready to evaluate.
    """
    return EndoFM()


def build_448() -> EndoFM:
    """Endo-FM at 448 pixels, named `endofm-vitb16-448`.

    Returns:
        The encoder, ready to evaluate.
    """
    return EndoFM(image_size=448)


def main(argv: list[str]) -> None:
    """Convert the release checkpoint to safetensors.

    Args:
        argv: Path of the release checkpoint, then path of the converted weights.
    """
    source, target = Path(argv[0]), Path(argv[1])
    target.parent.mkdir(parents=True, exist_ok=True)
    save_file(convert(source), target)
    print(f"converted {source} to {target}")


if __name__ == "__main__":
    main(sys.argv[1:])
