"""Endossl colonoscopy vision transformers of Hirsch et al. (2023), converted from their release.

The ViT-S/16, ViT-B/16 and ViT-L/16 were pretrained with Masked Siamese Networks on a private corpus
of colonoscopy videos and released at https://github.com/RoyHirsch/endossl under the BSD 3-Clause
licence, as Scenic Flax checkpoints beside TensorFlow SavedModels. The target encoder of MSN, saved
as `teacher_weights`, is the network the SavedModels export, and it is the one converted here.

`convert` maps the Flax checkpoint `jax_checkpoint/checkpoint_0` of a release folder to a timm
vision transformer, with no position embedding on the class token and the tanh approximation of GELU
used by Flax. Run it once per network, which needs `msgpack` only for reading the file. The
factories read it from `weights/` under the data root, which is `data` unless
`FIND_THOSE_POLYPS_DATA` names another, as in the commands below.

```bash
uv run --with msgpack python encoders/endossl.py vits16/jax_checkpoint/checkpoint_0 \
    data/weights/endossl-colon-vits16.safetensors
uv run polyps-evaluate encoders/endossl.py:vits encoders/endossl.py:vitb encoders/endossl.py:vitl
uv run polyps-evaluate encoders/endossl.py:vits_448 encoders/endossl.py:vitb_448 \
    encoders/endossl.py:vitl_448 --tasks "seg/*" "det/*"
```

On two random images, the class tokens of the converted ViT-S, ViT-B and ViT-L match the
representation of the official SavedModels to relative errors of 5e-7, 1e-5 and 2e-6. The
SavedModels hold no preprocessing, and neither the paper nor the release states the input range of
the pretraining, which ran on Scenic. Images are standardized with the ImageNet statistics, as the
ImageNet pipeline of Scenic does. Raw pixels in [0, 255], as the released inference script feeds
them before fine tuning, give near random frozen features. On 240 test images of Kvasir v2, k
nearest neighbour accuracy is 0.58 for the ViT-S and 0.50 for the ViT-B with raw pixels, against
0.83 and 0.82 with standardized ones, which pixels in [0, 1] or [-1, 1] match within noise. The
global feature is the class token and the dense feature the patch tokens, both after the final
normalization. The colonoscopy corpus is private and overlaps no registered dataset by record.
"""

import sys
from collections.abc import Mapping
from functools import partial
from pathlib import Path
from typing import Any, ClassVar, Literal

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from timm.layers.pos_embed import resample_abs_pos_embed
from timm.models.vision_transformer import VisionTransformer

from find_those_polyps.baselines import TokenEncoder
from find_those_polyps.data.paths import default_data_root
from find_those_polyps.models.encoder import patch_grid

Size = Literal["small", "base", "large"]

PATCH = 16
"""Side in pixels of the patches."""

TRAINED_SIZE = 224
"""Input side of the released position embeddings, a 14 by 14 grid."""

SHAPES: dict[str, tuple[int, int, int]] = {
    "small": (384, 12, 6),
    "base": (768, 12, 12),
    "large": (1024, 24, 16),
}
"""Embedding width, depth in blocks and attention heads of each network."""

TOWER = "teacher_weights"
"""Entry of the Flax checkpoint holding the MSN target encoder."""

_ATTENTION = ("query", "key", "value")


def read_checkpoint(path: Path) -> dict[str, Any]:
    """Tree of a Flax msgpack checkpoint, with arrays as numpy arrays.

    Args:
        path: File written by `flax.training.checkpoints`.

    Returns:
        The nested dictionaries of the checkpoint.
    """
    import msgpack  # type: ignore[import-not-found]

    def ext_hook(code: int, data: bytes) -> object:
        if code == 1:
            shape, dtype, buffer = msgpack.unpackb(data)
            return np.frombuffer(buffer, dtype=dtype).reshape(shape)
        if code == 3:
            dtype, buffer = msgpack.unpackb(data)
            return np.frombuffer(buffer, dtype=dtype)[0]
        return msgpack.ExtType(code, data)

    tree: dict[str, Any] = msgpack.unpackb(path.read_bytes(), ext_hook=ext_hook, raw=False)
    return tree


def convert(tree: Mapping[str, Any]) -> dict[str, torch.Tensor]:
    """State dictionary of a timm vision transformer from a Scenic ViT checkpoint.

    Args:
        tree: Checkpoint tree holding `TOWER`, as returned by `read_checkpoint`.

    Returns:
        Every weight of the network under the names of timm, with the position embeddings of
        the patches only.

    Raises:
        KeyError: If the checkpoint holds no target encoder.
    """
    if TOWER not in tree:
        raise KeyError(f"the checkpoint holds no {TOWER}")
    weights = tree[TOWER]

    def get(*names: str) -> torch.Tensor:
        node: Any = weights
        for name in names:
            node = node[name]
        return torch.from_numpy(np.array(node, dtype=np.float32))

    width = get("ToTokenSequence_0", "cls").shape[-1]
    state = {
        "cls_token": get("ToTokenSequence_0", "cls"),
        "pos_embed": get("ToTokenSequence_0", "posembed_input").reshape(1, -1, width),
        "patch_embed.proj.weight": get("ToTokenSequence_0", "embedding", "kernel").permute(
            3, 2, 0, 1
        ),
        "patch_embed.proj.bias": get("ToTokenSequence_0", "embedding", "bias"),
        "norm.weight": get("encoder_norm", "scale"),
        "norm.bias": get("encoder_norm", "bias"),
    }
    blocks = sorted(int(name.split("_")[1]) for name in weights if name.startswith("encoderblock_"))
    for index in blocks:
        block, prefix = f"encoderblock_{index}", f"blocks.{index}."
        attention = (block, "MultiHeadDotProductAttention_0")
        mlp = (block, "MlpBlock_0")
        for flax, timm_name in (("LayerNorm_0", "norm1"), ("LayerNorm_1", "norm2")):
            state[f"{prefix}{timm_name}.weight"] = get(block, flax, "scale")
            state[f"{prefix}{timm_name}.bias"] = get(block, flax, "bias")
        state[f"{prefix}attn.qkv.weight"] = torch.cat(
            [get(*attention, name, "kernel").reshape(width, width).T for name in _ATTENTION]
        )
        state[f"{prefix}attn.qkv.bias"] = torch.cat(
            [get(*attention, name, "bias").reshape(width) for name in _ATTENTION]
        )
        state[f"{prefix}attn.proj.weight"] = (
            get(*attention, "out", "kernel").reshape(width, width).T
        )
        state[f"{prefix}attn.proj.bias"] = get(*attention, "out", "bias")
        for flax, timm_name in (("Dense_0", "fc1"), ("Dense_1", "fc2")):
            state[f"{prefix}mlp.{timm_name}.weight"] = get(*mlp, flax, "kernel").T
            state[f"{prefix}mlp.{timm_name}.bias"] = get(*mlp, flax, "bias")
    return {name: value.contiguous() for name, value in state.items()}


def network(size: Size, image_size: int = TRAINED_SIZE) -> VisionTransformer:
    """Untrained timm vision transformer with the architecture of the release.

    Args:
        size: Width of the network.
        image_size: Side in pixels of the square input.

    Returns:
        The network without a classifier.
    """
    width, depth, heads = SHAPES[size]
    return VisionTransformer(
        img_size=image_size,
        patch_size=PATCH,
        embed_dim=width,
        depth=depth,
        num_heads=heads,
        num_classes=0,
        no_embed_class=True,
        act_layer=partial(torch.nn.GELU, approximate="tanh"),
    )


def default_weights(size: Size) -> Path:
    """Converted weights read when no path is given.

    Args:
        size: Width of the network.

    Returns:
        `weights/endossl-colon-vit<s|b|l>16.safetensors` under the data root.
    """
    return (
        default_data_root() / "weights" / f"endossl-colon-vit{EndoSSL.letters[size]}16.safetensors"
    )


class EndoSSL(TokenEncoder):
    """Endossl colonoscopy ViT, read from weights converted by `convert`.

    The name is `endossl-colon-vit<s|b|l>16`, followed by the input size when it is not 224 pixels.

    Attributes:
        pretrained_on: The private colonoscopy corpus of the release.
    """

    pretrained_on = ("endossl-colonoscopy",)
    letters: ClassVar[dict[str, str]] = {"small": "s", "base": "b", "large": "l"}

    def __init__(
        self, size: Size, image_size: int = TRAINED_SIZE, weights: str | Path | None = None
    ) -> None:
        """Load converted weights, resampling the position embeddings to the input size.

        Args:
            size: Width of the network.
            image_size: Side in pixels of the square input, 224 by default.
            weights: Converted weights, `default_weights(size)` when `None`.

        Raises:
            ValueError: If the size is unknown or the input side is not a multiple of sixteen.
            FileNotFoundError: If the weights were not converted.
        """
        if size not in self.letters:
            raise ValueError(f"unknown endossl size {size!r}")
        if image_size % PATCH:
            raise ValueError(f"image_size must be a multiple of {PATCH}, got {image_size}")
        path = Path(weights) if weights is not None else default_weights(size)
        if not path.is_file():
            raise FileNotFoundError(
                f"missing endossl weights {path}, convert the release checkpoint with "
                f"`uv run --with msgpack python encoders/endossl.py <checkpoint_0> {path}`"
            )
        state = load_file(path)
        side = image_size // PATCH
        state["pos_embed"] = resample_abs_pos_embed(
            state["pos_embed"], new_size=[side, side], num_prefix_tokens=0
        )
        backbone = network(size, image_size)
        letter = self.letters[size]
        backbone.load_state_dict(state)
        super().__init__(
            backbone,
            name=f"endossl-colon-vit{letter}16"
            + ("" if image_size == TRAINED_SIZE else f"-{image_size}"),
            description=f"Endossl MSN ViT-{letter.upper()}/16 on private colonoscopy video.",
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


def vits() -> EndoSSL:
    """Endossl colonoscopy ViT-S/16 at 224 pixels, named `endossl-colon-vits16`.

    Returns:
        The encoder, ready to evaluate.
    """
    return EndoSSL("small")


def vitb() -> EndoSSL:
    """Endossl colonoscopy ViT-B/16 at 224 pixels, named `endossl-colon-vitb16`.

    Returns:
        The encoder, ready to evaluate.
    """
    return EndoSSL("base")


def vits_448() -> EndoSSL:
    """Endossl colonoscopy ViT-S/16 at 448 pixels, named `endossl-colon-vits16-448`.

    Returns:
        The encoder, ready to evaluate.
    """
    return EndoSSL("small", image_size=448)


def vitb_448() -> EndoSSL:
    """Endossl colonoscopy ViT-B/16 at 448 pixels, named `endossl-colon-vitb16-448`.

    Returns:
        The encoder, ready to evaluate.
    """
    return EndoSSL("base", image_size=448)


def main(argv: list[str]) -> None:
    """Convert a release checkpoint to safetensors.

    Args:
        argv: Path of the Flax checkpoint, then path of the converted weights.
    """
    source, target = Path(argv[0]), Path(argv[1])
    target.parent.mkdir(parents=True, exist_ok=True)
    save_file(convert(read_checkpoint(source)), target)
    print(f"converted {source} to {target}")


def vitl() -> EndoSSL:
    """Endossl colonoscopy ViT-L/16, named `endossl-colon-vitl16`.

    Returns:
        The encoder, ready to evaluate.
    """
    return EndoSSL("large")


def vitl_448() -> EndoSSL:
    """Endossl colonoscopy ViT-L/16 at 448 pixels, named `endossl-colon-vitl16-448`.

    Returns:
        The encoder, ready to evaluate.
    """
    return EndoSSL("large", image_size=448)


if __name__ == "__main__":
    main(sys.argv[1:])
