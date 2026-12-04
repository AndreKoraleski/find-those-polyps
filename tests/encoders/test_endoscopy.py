"""Offline tests of the EndoViT, Endo-FM and EndoVLM encoders, on stand in checkpoints."""

import argparse
from pathlib import Path
from types import ModuleType

import pytest
import torch
from timm.models.vision_transformer import Block

from find_those_polyps.evaluation.__main__ import _module

ENCODERS = Path(__file__).parents[2] / "encoders"


def _load(name: str) -> ModuleType:
    module = _module(str(ENCODERS / f"{name}.py"))
    assert isinstance(module, ModuleType)
    return module


def test_endovit_convert_drops_the_decoder(tmp_path: Path) -> None:
    endovit = _load("endovit")
    weights = {
        "cls_token": torch.zeros(1, 1, 4),
        "blocks.0.norm1.weight": torch.ones(4),
        "mask_token": torch.zeros(1, 1, 4),
        "decoder_embed.weight": torch.zeros(4, 4),
        "decoder_blocks.0.norm1.weight": torch.ones(4),
    }
    path = tmp_path / "pytorch_model.bin"
    torch.save({"model": weights, "epoch": 14, "args": argparse.Namespace(input_size=224)}, path)
    assert set(endovit.convert(path)) == {"cls_token", "blocks.0.norm1.weight"}


def test_endofm_convert_keeps_the_teacher_backbone(tmp_path: Path) -> None:
    endofm = _load("endofm")
    teacher = {
        "backbone.cls_token": torch.zeros(1, 1, 4),
        "backbone.time_embed": torch.zeros(1, 8, 4),
        "head.mlp.0.weight": torch.zeros(4, 4),
    }
    path = tmp_path / "endo_fm.pth"
    student = {"backbone.cls_token": torch.ones(1, 1, 4)}
    torch.save({"teacher": teacher, "student": student, "args": argparse.Namespace()}, path)
    converted = endofm.convert(path)
    assert set(converted) == {"cls_token", "time_embed"}
    assert torch.equal(converted["cls_token"], torch.zeros(1, 1, 4))


def test_endofm_block_adds_the_single_frame_temporal_residual() -> None:
    endofm = _load("endofm")
    torch.manual_seed(0)
    block = endofm.FrameBlock(8, 2).eval()
    tokens = torch.randn(3, 5, 8)
    with torch.no_grad():
        value = block.temporal_attn.qkv(block.temporal_norm1(tokens[:, 1:]))[..., 16:]
        residual = block.temporal_fc(block.temporal_attn.proj(value))
        expected = torch.cat([tokens[:, :1], tokens[:, 1:] + residual], dim=1)
        expected = Block.forward(block, expected)
        assert torch.allclose(block(tokens), expected, atol=1e-6)


def test_endovlm_convert_keeps_the_vision_encoder(tmp_path: Path) -> None:
    endovlm = _load("endovlm")
    weights = {
        "encoder.cls_token": torch.zeros(1, 1, 4),
        "encoder.rope_embed.periods": torch.ones(2),
        "text_encoder.embeddings.weight": torch.zeros(4, 4),
        "decoder_pred.weight": torch.zeros(4, 4),
    }
    path = tmp_path / "endovlm_vitb16.pth"
    torch.save({"model": weights}, path)
    assert set(endovlm.convert(path)) == {"cls_token", "rope_embed.periods"}


@pytest.mark.parametrize(
    ("name", "factory"), [("endovit", "EndoViT"), ("endofm", "EndoFM"), ("endovlm", "EndoVLM")]
)
def test_missing_weights_raise(name: str, factory: str, tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="convert the release checkpoint"):
        getattr(_load(name), factory)(weights=tmp_path / "absent.safetensors")


@pytest.mark.parametrize("name", ["endovit", "endofm", "endovlm"])
def test_input_side_must_be_a_multiple_of_sixteen(name: str) -> None:
    module = _load(name)
    factory = {"endovit": "EndoViT", "endofm": "EndoFM", "endovlm": "EndoVLM"}[name]
    with pytest.raises(ValueError, match="multiple of 16"):
        getattr(module, factory)(image_size=230)
