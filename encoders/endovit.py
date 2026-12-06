"""EndoViT of Batic et al. (2024), a MAE ViT-B/16 continued on laparoscopic surgery video.

EndoViT continues the ImageNet-1k MAE ViT-B/16 for 15 epochs on Endo700k, 743,724 frames of nine
public laparoscopic and robotic surgery datasets, none of them gastrointestinal. The weights are the
`pytorch_model.bin` of https://huggingface.co/egeozsoy/EndoViT, which its card recommends as the
feature extractor and tags Apache 2.0. `convert` keeps the encoder of that checkpoint, without the
MAE decoder and the optimizer state, as plain tensors. Run it once. The factories read it from
`weights/` under the data root, which is `data` unless `FIND_THOSE_POLYPS_DATA` names another, as in
the commands below.

```bash
uv run python encoders/endovit.py pytorch_model.bin data/weights/endovit-vitb16.safetensors
uv run polyps-evaluate encoders/endovit.py:build
uv run polyps-evaluate encoders/endovit.py:build_448 --tasks "seg/*" "det/*"
```

Images are standardized with the Endo700k statistics of the release. The global feature is the class
token and the dense feature the patch tokens, both after the final normalization.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from numpy.typing import NDArray
from safetensors.torch import load_file, save_file
from timm.layers.pos_embed import resample_abs_pos_embed
from timm.models.vision_transformer import VisionTransformer

from find_those_polyps.baselines import TokenEncoder
from find_those_polyps.data.paths import default_data_root
from find_those_polyps.models.encoder import patch_grid
from find_those_polyps.models.transforms import normalize, resize

PATCH = 16
"""Side in pixels of the patches."""

TRAINED_SIZE = 224
"""Input side of the released position embeddings."""

MEAN = (0.3464, 0.2280, 0.2228)
"""Mean of each channel over Endo700k, from the release."""

STD = (0.2520, 0.2128, 0.2093)
"""Standard deviation of each channel over Endo700k, from the release."""

WEIGHTS = "endovit-vitb16.safetensors"
"""File name of the converted weights under `weights/` of the data root."""


def convert(source: Path) -> dict[str, torch.Tensor]:
    """Encoder weights of the release checkpoint.

    Args:
        source: The `pytorch_model.bin` of the release, read without running pickled code.

    Returns:
        The tensors of the encoder under the names of timm.
    """
    with torch.serialization.safe_globals([argparse.Namespace]):
        checkpoint = torch.load(source, map_location="cpu", weights_only=True)
    return {
        name: value.contiguous()
        for name, value in checkpoint["model"].items()
        if not name.startswith("decoder") and name != "mask_token"
    }


class EndoViT(TokenEncoder):
    """EndoViT ViT-B/16, read from weights converted by `convert`.

    The name is `endovit-vitb16`, followed by the input size when it is not 224 pixels.

    Attributes:
        pretrained_on: Endo700k and the ImageNet-1k images of the MAE it continues.
    """

    pretrained_on = ("endo700k", "imagenet-1k")

    def __init__(self, image_size: int = TRAINED_SIZE, weights: str | Path | None = None) -> None:
        """Load converted weights, resampling the position embeddings to the input size.

        Args:
            image_size: Side in pixels of the square input, 224 by default.
            weights: Converted weights, `weights/endovit-vitb16.safetensors` under the data root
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
                f"missing EndoViT weights {path}, convert the release checkpoint with "
                f"`uv run python encoders/endovit.py pytorch_model.bin {path}`"
            )
        state = load_file(path)
        side = image_size // PATCH
        state["pos_embed"] = resample_abs_pos_embed(
            state["pos_embed"], new_size=[side, side], num_prefix_tokens=1
        )
        backbone = VisionTransformer(
            img_size=image_size,
            patch_size=PATCH,
            embed_dim=768,
            depth=12,
            num_heads=12,
            num_classes=0,
        )
        backbone.load_state_dict(state)
        super().__init__(
            backbone,
            name="endovit-vitb16" + ("" if image_size == TRAINED_SIZE else f"-{image_size}"),
            description="EndoViT MAE ViT-B/16 continued on Endo700k laparoscopic surgery video.",
            image_size=image_size,
        )

    def preprocess(self, image: NDArray[np.uint8]) -> torch.Tensor:
        """Resize an RGB image and standardize it with the Endo700k statistics.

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


def build() -> EndoViT:
    """EndoViT at 224 pixels, named `endovit-vitb16`.

    Returns:
        The encoder, ready to evaluate.
    """
    return EndoViT()


def build_448() -> EndoViT:
    """EndoViT at 448 pixels, named `endovit-vitb16-448`.

    Returns:
        The encoder, ready to evaluate.
    """
    return EndoViT(image_size=448)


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
