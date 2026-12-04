from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from find_those_polyps.evaluation.__main__ import _module
from find_those_polyps.models import run
from find_those_polyps.models.transforms import IMAGENET_MEAN, IMAGENET_STD

ENDOSSL = Path(__file__).parents[2] / "encoders" / "endossl.py"
WIDTH, HEADS, DEPTH, GRID = 8, 2, 12, 2


def _endossl() -> ModuleType:
    module = _module(str(ENDOSSL))
    assert isinstance(module, ModuleType)
    return module


def _tree(seed: int = 0) -> dict[str, Any]:
    """Random Scenic ViT checkpoint with the layout of the release, at a small width."""
    rng = np.random.default_rng(seed)
    head = WIDTH // HEADS

    def r(*shape: int) -> np.ndarray:
        return rng.normal(0, 0.2, shape).astype(np.float32)

    def norm() -> dict[str, np.ndarray]:
        return {"scale": 1 + r(WIDTH), "bias": r(WIDTH)}

    weights: dict[str, Any] = {
        "ToTokenSequence_0": {
            "cls": r(1, 1, WIDTH),
            "posembed_input": r(1, GRID, GRID, WIDTH),
            "embedding": {"kernel": r(16, 16, 3, WIDTH), "bias": r(WIDTH)},
        },
        "encoder_norm": norm(),
        "output_projection": {"Dense_0": {"kernel": r(WIDTH, 4), "bias": r(4)}},
    }
    for index in range(DEPTH):
        attention = {
            name: {"kernel": r(WIDTH, HEADS, head), "bias": r(HEADS, head)}
            for name in ("query", "key", "value")
        }
        attention["out"] = {"kernel": r(HEADS, head, WIDTH), "bias": r(WIDTH)}
        weights[f"encoderblock_{index}"] = {
            "LayerNorm_0": norm(),
            "LayerNorm_1": norm(),
            "MultiHeadDotProductAttention_0": attention,
            "MlpBlock_0": {
                "Dense_0": {"kernel": r(WIDTH, 4 * WIDTH), "bias": r(4 * WIDTH)},
                "Dense_1": {"kernel": r(4 * WIDTH, WIDTH), "bias": r(WIDTH)},
            },
        }
    return {"teacher_weights": weights, "student_weights": _drift(weights), "global_step": 3}


def _drift(tree: Any) -> Any:
    """Copy of a tree with every array shifted, standing for the MSN student."""
    if isinstance(tree, dict):
        return {key: _drift(value) for key, value in tree.items()}
    return tree + 1


def _scenic(weights: dict[str, Any], images: np.ndarray) -> np.ndarray:
    """Class token of the Scenic ViT forward pass, written from the Flax layout in numpy."""

    def layer_norm(x: np.ndarray, p: dict[str, np.ndarray]) -> np.ndarray:
        mean, var = x.mean(-1, keepdims=True), x.var(-1, keepdims=True)
        out: np.ndarray = (x - mean) / np.sqrt(var + 1e-6) * p["scale"] + p["bias"]
        return out

    def gelu(x: np.ndarray) -> np.ndarray:
        out: np.ndarray = 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x**3)))
        return out

    tokens = weights["ToTokenSequence_0"]
    batch, side = images.shape[0], images.shape[1] // 16
    patches = images.reshape(batch, side, 16, side, 16, 3).transpose(0, 1, 3, 2, 4, 5)
    x = np.einsum("bhwijc,ijcd->bhwd", patches, tokens["embedding"]["kernel"])
    x = (x + tokens["embedding"]["bias"] + tokens["posembed_input"]).reshape(batch, -1, WIDTH)
    x = np.concatenate([np.repeat(tokens["cls"], batch, 0), x], axis=1)
    for index in range(DEPTH):
        block = weights[f"encoderblock_{index}"]
        attention = block["MultiHeadDotProductAttention_0"]
        y = layer_norm(x, block["LayerNorm_0"])
        q, k, v = (
            np.einsum("btd,dhk->bthk", y, attention[n]["kernel"]) + attention[n]["bias"]
            for n in ("query", "key", "value")
        )
        logits = np.einsum("bqhk,bthk->bhqt", q, k) / np.sqrt(q.shape[-1])
        weights_ = np.exp(logits - logits.max(-1, keepdims=True))
        weights_ /= weights_.sum(-1, keepdims=True)
        mixed = np.einsum("bhqt,bthk->bqhk", weights_, v)
        x = x + np.einsum("bqhk,hkd->bqd", mixed, attention["out"]["kernel"])
        x = x + attention["out"]["bias"]
        mlp = block["MlpBlock_0"]
        y = layer_norm(x, block["LayerNorm_1"])
        y = gelu(y @ mlp["Dense_0"]["kernel"] + mlp["Dense_0"]["bias"])
        x = x + y @ mlp["Dense_1"]["kernel"] + mlp["Dense_1"]["bias"]
    out: np.ndarray = layer_norm(x, weights["encoder_norm"])[:, 0]
    return out


@pytest.fixture
def small(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """The encoder module with a small width standing for ViT-S."""
    module = _endossl()
    shape = (WIDTH, DEPTH, HEADS)
    monkeypatch.setattr(module, "SHAPES", {"small": shape, "base": shape, "large": shape})
    return module


def test_the_conversion_reproduces_the_scenic_forward_pass(small: ModuleType) -> None:
    tree = _tree()
    net = small.network("small", image_size=16 * GRID)
    net.load_state_dict(small.convert(tree))
    images = np.random.default_rng(1).uniform(0, 255, (2, 16 * GRID, 16 * GRID, 3))
    images = images.astype(np.float32)
    with torch.no_grad():
        tokens = net.forward_features(torch.from_numpy(images).permute(0, 3, 1, 2))
    expected = _scenic(tree["teacher_weights"], images)
    np.testing.assert_allclose(tokens[:, 0].numpy(), expected, rtol=1e-4, atol=1e-4)


def test_the_target_encoder_is_converted_and_heads_are_dropped(small: ModuleType) -> None:
    tree = _tree()
    state = small.convert(tree)
    assert torch.equal(
        state["cls_token"], torch.from_numpy(tree["teacher_weights"]["ToTokenSequence_0"]["cls"])
    )
    assert not any("output_projection" in name for name in state)
    assert state["pos_embed"].shape == (1, GRID * GRID, WIDTH)
    with pytest.raises(KeyError, match="teacher_weights"):
        small.convert({"student_weights": tree["student_weights"]})


def test_the_msgpack_reader_restores_flax_arrays(tmp_path: Path) -> None:
    msgpack = pytest.importorskip("msgpack")
    array = np.arange(6, dtype=np.float32).reshape(2, 3)
    packed = msgpack.packb(
        {
            "teacher_weights": {
                "w": msgpack.ExtType(1, msgpack.packb((array.shape, "float32", array.tobytes())))
            },
            "global_step": msgpack.ExtType(3, msgpack.packb(("int32", np.int32(7).tobytes()))),
        }
    )
    path = tmp_path / "checkpoint_0"
    path.write_bytes(packed)
    tree = _endossl().read_checkpoint(path)
    np.testing.assert_array_equal(tree["teacher_weights"]["w"], array)
    assert tree["global_step"] == 7


def test_the_encoder_standardizes_pixels_and_resamples_positions(
    small: ModuleType, tmp_path: Path
) -> None:
    path = tmp_path / "endossl.safetensors"
    save_file(small.convert(_tree()), path)
    encoder = small.EndoSSL("small", image_size=64, weights=path)
    image = np.full((20, 30, 3), 200, dtype=np.uint8)
    expected = (200 / 255 - torch.tensor(IMAGENET_MEAN)) / torch.tensor(IMAGENET_STD)
    assert torch.allclose(encoder.preprocess(image), expected.view(3, 1, 1).expand(3, 64, 64))
    images = [np.random.default_rng(0).integers(0, 255, (30, 40, 3), dtype=np.uint8)] * 2
    with torch.inference_mode():
        global_features = run(encoder, images, torch.device("cpu"))
        dense = run(encoder, images, torch.device("cpu"), dense=True)
    assert global_features.shape == (2, WIDTH)
    assert dense.shape == (2, WIDTH, 4, 4)
    assert encoder.name == "endossl-colon-vits16-64"
    assert encoder.card.pretrained_on == ("endossl-colonoscopy",)
    assert not any(p.requires_grad for p in encoder.parameters())


def test_missing_weights_and_bad_sizes_are_refused(small: ModuleType, tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="convert the release checkpoint"):
        small.EndoSSL("small", weights=tmp_path / "absent.safetensors")
    with pytest.raises(ValueError, match="multiple of 16"):
        small.EndoSSL("small", image_size=230, weights=tmp_path / "absent.safetensors")
    with pytest.raises(ValueError, match="unknown"):
        small.EndoSSL("huge", weights=tmp_path / "absent.safetensors")


def test_the_large_network_is_named_and_shaped_as_the_release(
    small: ModuleType, tmp_path: Path
) -> None:
    path = tmp_path / "endossl.safetensors"
    save_file(small.convert(_tree()), path)
    assert small.EndoSSL("large", image_size=32, weights=path).name == "endossl-colon-vitl16-32"
    assert _endossl().SHAPES["large"] == (1024, 24, 16)
