from pathlib import Path

import numpy as np
import pytest
import timm
import torch
from timm.models.vision_transformer import VisionTransformer

from find_those_polyps.baselines import BiomedCLIP
from find_those_polyps.baselines import biomedclip as module
from find_those_polyps.models import run


def _small(img_size: int = 32) -> VisionTransformer:
    """Small random vision transformer with the patches of BiomedCLIP."""
    return VisionTransformer(
        img_size=img_size, patch_size=16, embed_dim=8, depth=1, num_heads=2, num_classes=0
    )


@pytest.fixture
def small(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, int]]:
    """Replace the timm factory by a small transformer, recording what was requested."""
    calls: list[tuple[str, int]] = []

    def fake(
        name: str, pretrained: bool = False, num_classes: int = 0, img_size: int = 224
    ) -> VisionTransformer:
        assert not pretrained and num_classes == 0
        calls.append((name, img_size))
        return _small(img_size)

    monkeypatch.setattr(timm, "create_model", fake)
    return calls


@pytest.fixture
def checkpoint(tmp_path: Path) -> tuple[Path, dict[str, torch.Tensor]]:
    """Open_clip checkpoint with a seeded vision tower, a text tower and a projection."""
    torch.manual_seed(0)
    trunk = _small().state_dict()
    content: dict[str, torch.Tensor] = {f"visual.trunk.{n}": v for n, v in trunk.items()}
    content["visual.head.proj.weight"] = torch.zeros(4, 8)
    content["text.transformer.embeddings.word_embeddings.weight"] = torch.zeros(5, 8)
    content["logit_scale"] = torch.tensor(1.0)
    path = tmp_path / "open_clip_pytorch_model.bin"
    torch.save(content, path)
    return path, trunk


def test_the_vision_tower_reaches_every_layer(
    small: list[tuple[str, int]], checkpoint: tuple[Path, dict[str, torch.Tensor]]
) -> None:
    path, trunk = checkpoint
    loaded = module.load_backbone(path, 32).state_dict()
    assert loaded.keys() == trunk.keys()
    for name, value in trunk.items():
        assert torch.equal(loaded[name], value), name
    assert small == [("vit_base_patch16_224", 32)]


def test_position_embeddings_follow_the_input_size(
    small: list[tuple[str, int]], checkpoint: tuple[Path, dict[str, torch.Tensor]]
) -> None:
    path, trunk = checkpoint
    encoder = BiomedCLIP(image_size=64, weights=path)
    pos_embed, cls_token = encoder.backbone.pos_embed, encoder.backbone.cls_token
    assert pos_embed is not None and cls_token is not None
    assert pos_embed.shape == (1, 1 + 16, 8)
    assert torch.equal(cls_token, trunk["cls_token"])
    images = [np.random.default_rng(0).integers(0, 255, (30, 40, 3), dtype=np.uint8)] * 2
    with torch.inference_mode():
        global_features = run(encoder, images, torch.device("cpu"))
        dense = run(encoder, images, torch.device("cpu"), dense=True)
        tokens = encoder(torch.stack([encoder.preprocess(image) for image in images]))
    assert global_features.shape == (2, 8)
    assert dense.shape == (2, 8, 4, 4)
    assert torch.equal(global_features, tokens[:, 0])
    assert torch.equal(dense[:, :, 0, 1], tokens[:, 2])
    assert encoder.name == "biomedclip-vitb16-64"
    assert encoder.card.pretrained_on == ("pmc-15m",)
    assert not any(p.requires_grad for p in encoder.parameters())


def test_images_are_standardized_with_the_clip_statistics(
    small: list[tuple[str, int]], checkpoint: tuple[Path, dict[str, torch.Tensor]]
) -> None:
    encoder = BiomedCLIP(image_size=32, weights=checkpoint[0])
    mean = np.round(np.array(module.CLIP_MEAN) * 255)
    image = np.broadcast_to(mean, (20, 20, 3)).astype(np.uint8)
    assert encoder.preprocess(image).abs().max() < 0.01


def test_the_default_weights_are_pinned(
    small: list[tuple[str, int]],
    checkpoint: tuple[Path, dict[str, torch.Tensor]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requested: list[tuple[str, str, str]] = []

    def download(repo: str, filename: str, revision: str) -> str:
        requested.append((repo, filename, revision))
        return str(checkpoint[0])

    monkeypatch.setattr(module, "hf_hub_download", download)
    assert BiomedCLIP().name == "biomedclip-vitb16"
    assert requested == [(module.REPO, module.FILENAME, module.REVISION)]


def test_foreign_checkpoints_and_sizes_are_refused(
    small: list[tuple[str, int]], tmp_path: Path
) -> None:
    path = tmp_path / "model.bin"
    torch.save({"text.proj.weight": torch.zeros(2, 2)}, path)
    with pytest.raises(KeyError, match="no BiomedCLIP vision tower"):
        module.load_backbone(path, 32)
    torch.save({"visual.trunk.cls_token": torch.zeros(1, 1, 8)}, path)
    with pytest.raises(RuntimeError, match="Missing key"):
        module.load_backbone(path, 32)
    with pytest.raises(ValueError, match="multiple of 16"):
        BiomedCLIP(image_size=224 + 14, weights=path)
