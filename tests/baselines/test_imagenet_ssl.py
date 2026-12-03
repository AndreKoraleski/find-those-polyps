from pathlib import Path

import numpy as np
import pytest
import timm
import torch
from timm.models.vision_transformer import VisionTransformer
from torchvision.models import resnet50

from find_those_polyps.baselines import DINOResNet50, DINOViT, MAEViT, MoCoV3ViT, imagenet_ssl
from find_those_polyps.baselines.imagenet_ssl import moco_state
from find_those_polyps.models import run


@pytest.fixture
def requested(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, bool, int]]:
    """Replace the timm factory by a small random transformer, recording what was requested."""
    calls: list[tuple[str, bool, int]] = []

    def fake(name: str, pretrained: bool = False, img_size: int = 224) -> VisionTransformer:
        calls.append((name, pretrained, img_size))
        return VisionTransformer(
            img_size=img_size, patch_size=16, embed_dim=8, depth=1, num_heads=2
        )

    monkeypatch.setattr(timm, "create_model", fake)
    return calls


@pytest.mark.parametrize("kind", [DINOViT, MAEViT])
def test_self_supervised_vit_exposes_class_and_patch_tokens(
    requested: list[tuple[str, bool, int]], kind: type[DINOViT] | type[MAEViT]
) -> None:
    encoder = kind(image_size=32)
    images = [np.random.default_rng(0).integers(0, 255, (40, 30, 3), dtype=np.uint8)] * 2
    device = torch.device("cpu")
    with torch.inference_mode():
        global_features = run(encoder, images, device)
        dense = run(encoder, images, device, dense=True)
        tokens = encoder(torch.stack([encoder.preprocess(image) for image in images]))
    assert global_features.shape == (2, 8)
    assert dense.shape == (2, 8, 2, 2)
    assert torch.equal(global_features, tokens[:, 0])
    assert torch.equal(dense[:, :, 0, 1], tokens[:, 2])
    assert torch.equal(dense[:, :, 1, 0], tokens[:, 3])
    assert encoder.has_dense
    assert encoder.card.pretrained_on == ("imagenet-1k",)
    assert not any(p.requires_grad for p in encoder.parameters())
    assert requested == [(kind.weights, True, 32)]


def test_self_supervised_vit_names_follow_method_and_resolution(
    requested: list[tuple[str, bool, int]],
) -> None:
    assert DINOViT().name == "imagenet-dino-vitb16"
    assert MAEViT().name == "imagenet-mae-vitb16"
    assert DINOViT(image_size=448).name == "imagenet-dino-vitb16-448"
    assert MAEViT(image_size=448).name == "imagenet-mae-vitb16-448"
    assert [name for name, _, _ in requested] == [
        "vit_base_patch16_224.dino",
        "vit_base_patch16_224.mae",
        "vit_base_patch16_224.dino",
        "vit_base_patch16_224.mae",
    ]


def test_self_supervised_vit_rejects_sizes_it_cannot_serve(
    requested: list[tuple[str, bool, int]],
) -> None:
    with pytest.raises(ValueError, match="multiple of 16"):
        DINOViT(image_size=224 + 14)
    assert requested == []


def _tiny_vit(img_size: int = 224, num_classes: int = 1000, **_: object) -> VisionTransformer:
    return VisionTransformer(
        img_size=img_size, patch_size=16, embed_dim=8, depth=1, num_heads=2, num_classes=num_classes
    )


def test_moco_v3_reads_the_base_encoder_and_resizes_its_positions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = _tiny_vit(32, num_classes=0)
    state = {f"module.base_encoder.{k}": v for k, v in source.state_dict().items()}
    state["module.base_encoder.head.0.weight"] = torch.zeros(3, 8)
    state["module.momentum_encoder.cls_token"] = torch.ones(1, 1, 8)
    path = tmp_path / "moco.pth.tar"
    torch.save({"arch": "vit_base", "state_dict": state}, path)
    monkeypatch.setattr(imagenet_ssl, "fetch_checkpoint", lambda url, digest: path)
    monkeypatch.setattr(timm, "create_model", lambda name, **kwargs: _tiny_vit(**kwargs))
    encoder = MoCoV3ViT(image_size=64)
    assert encoder.name == "imagenet-mocov3-vitb16-64"
    assert encoder.card.pretrained_on == ("imagenet-1k",)
    backbone = encoder.backbone
    assert isinstance(backbone, VisionTransformer)
    assert backbone.cls_token is not None and source.cls_token is not None
    assert torch.equal(backbone.cls_token, source.cls_token)
    assert backbone.pos_embed is not None and backbone.pos_embed.shape == (1, 1 + 16, 8)
    images = [np.zeros((64, 64, 3), dtype=np.uint8)]
    with torch.inference_mode():
        assert run(encoder, images, torch.device("cpu"), dense=True).shape == (1, 8, 4, 4)


def test_moco_v3_refuses_a_checkpoint_without_its_base_encoder() -> None:
    with pytest.raises(KeyError, match="MoCo v3"):
        moco_state({"state_dict": {"module.momentum_encoder.cls_token": torch.ones(1)}})


def test_dino_resnet50_reads_the_official_backbone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = resnet50(weights=None)
    path = tmp_path / "dino_resnet50_pretrain.pth"
    torch.save({k: v for k, v in source.state_dict().items() if not k.startswith("fc.")}, path)
    monkeypatch.setattr(imagenet_ssl, "fetch_checkpoint", lambda url, digest: path)
    encoder = DINOResNet50(image_size=448)
    assert encoder.name == "imagenet-dino-resnet50-448"
    assert encoder.card.pretrained_on == ("imagenet-1k",)
    assert torch.equal(encoder.backbone.conv1.weight, source.conv1.weight)


def test_checkpoints_are_downloaded_once_with_their_digest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[str, str, str | None]] = []

    def download(url: str, destination: str, hash_prefix: str | None = None) -> None:
        calls.append((url, destination, hash_prefix))
        Path(destination).write_bytes(b"weights")

    monkeypatch.setattr(torch.hub, "get_dir", lambda: str(tmp_path))
    monkeypatch.setattr(torch.hub, "download_url_to_file", download)
    first = imagenet_ssl.fetch_checkpoint("https://host/a/model.pth", "abc")
    second = imagenet_ssl.fetch_checkpoint("https://host/a/model.pth", "abc")
    assert first == second == tmp_path / "checkpoints" / "model.pth"
    assert calls == [("https://host/a/model.pth", str(first), "abc")]
