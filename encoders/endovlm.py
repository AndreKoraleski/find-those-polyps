"""Vision encoder of EndoVLM of Yi et al. (2026), a GI endoscopy vision language model.

EndoVLM pairs a DINOv3 ViT-B/16, with four register tokens and rotary position embeddings, with a
text encoder, trained on 18.6 M images of 348 K private gastroscopy and colonoscopy examinations
with their reports. The weights are the `endovlm_vitb16.pth` of
https://huggingface.co/Scatteredrain/EndoVLM, under the DINOv3 License, whose clause 1.b.ii asks
that published results acknowledge the use of DINO Materials. `convert` keeps the vision encoder of
that checkpoint as plain tensors. Run it once. The factories read it from `weights/` under the data
root, which is `data` unless `FIND_THOSE_POLYPS_DATA` names another, as in the commands below.

```bash
uv run python encoders/endovlm.py endovlm_vitb16.pth data/weights/endovlm-vitb16.safetensors
uv run polyps-evaluate encoders/endovlm.py:build
uv run polyps-evaluate encoders/endovlm.py:build_448 --tasks "seg/*" "det/*"
```

The encoder is the DINOv3 network of timm, with the layer normalizations of epsilon 1e-6 and the
rotary periods of the release. Its rotary embeddings follow the input size, so no embedding is
resampled. Images are standardized with the ImageNet statistics, as in the release. The global
feature is the class token and the dense feature the patch tokens without the registers, both after
the final normalization. The paper states that every public dataset it evaluates on is disjoint
from the private corpus, and whether the network started from DINOv3 weights is not stated.
"""

import sys
from functools import partial
from pathlib import Path

import timm
import torch
from safetensors.torch import load_file, save_file
from timm.layers.norm import LayerNorm
from timm.models.eva import checkpoint_filter_fn

from find_those_polyps.baselines import TokenEncoder
from find_those_polyps.data.paths import default_data_root
from find_those_polyps.models.encoder import patch_grid

PATCH = 16
"""Side in pixels of the patches."""

TRAINED_SIZE = 224
"""Input side of the pretraining."""

WEIGHTS = "endovlm-vitb16.safetensors"
"""File name of the converted weights under `weights/` of the data root."""

PREFIX = "encoder."
"""Prefix of the vision encoder weights in the release checkpoint."""

PERIODS = "rope_embed.periods"
"""Name of the rotary periods in the release."""


def convert(source: Path) -> dict[str, torch.Tensor]:
    """Vision encoder weights of the release checkpoint.

    Args:
        source: The `endovlm_vitb16.pth` of the release, read without running pickled code.

    Returns:
        The tensors of the vision encoder under the names of the release.
    """
    checkpoint = torch.load(source, map_location="cpu", weights_only=True)
    return {
        name.removeprefix(PREFIX): value.contiguous()
        for name, value in checkpoint["model"].items()
        if name.startswith(PREFIX)
    }


class EndoVLM(TokenEncoder):
    """EndoVLM vision encoder, read from weights converted by `convert`.

    The name is `endovlm-vitb16`, followed by the input size when it is not 224 pixels.

    Attributes:
        pretrained_on: The private examinations of the release.
    """

    pretrained_on = ("endovlm-private",)

    def __init__(self, image_size: int = TRAINED_SIZE, weights: str | Path | None = None) -> None:
        """Load converted weights into the DINOv3 network of timm.

        Args:
            image_size: Side in pixels of the square input, 224 by default.
            weights: Converted weights, `weights/endovlm-vitb16.safetensors` under the data root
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
                f"missing EndoVLM weights {path}, convert the release checkpoint with "
                f"`uv run python encoders/endovlm.py endovlm_vitb16.pth {path}`"
            )
        state = load_file(path)
        backbone = timm.create_model(
            "vit_base_patch16_dinov3",
            pretrained=False,
            num_classes=0,
            img_size=image_size,
            norm_layer=partial(LayerNorm, eps=1e-6),
        )
        backbone.load_state_dict(checkpoint_filter_fn(state, backbone))
        with torch.no_grad():
            backbone.get_buffer("rope.periods").copy_(state[PERIODS].float())
        super().__init__(
            backbone,  # type: ignore[arg-type]
            name="endovlm-vitb16" + ("" if image_size == TRAINED_SIZE else f"-{image_size}"),
            description="EndoVLM DINOv3 ViT-B/16 trained with reports of private GI endoscopy.",
            image_size=image_size,
        )

    def postprocess_dense(self, output: torch.Tensor) -> torch.Tensor:
        """Dense feature map of a batch.

        Args:
            output: Tokens returned by `forward`.

        Returns:
            The patch tokens without the registers as a map of shape (B, D, S/16, S/16).
        """
        return patch_grid(output[:, self.backbone.num_prefix_tokens :], self.image_size // PATCH)


def build() -> EndoVLM:
    """EndoVLM at 224 pixels, named `endovlm-vitb16`.

    Returns:
        The encoder, ready to evaluate.
    """
    return EndoVLM()


def build_448() -> EndoVLM:
    """EndoVLM at 448 pixels, named `endovlm-vitb16-448`.

    Returns:
        The encoder, ready to evaluate.
    """
    return EndoVLM(image_size=448)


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
