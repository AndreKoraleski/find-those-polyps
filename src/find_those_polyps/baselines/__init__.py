"""Reference encoders that bound and validate the benchmark."""

from find_those_polyps.baselines.biomedclip import BiomedCLIP
from find_those_polyps.baselines.deit import ImageNetViT, RandomViT
from find_those_polyps.baselines.dinov2 import DINOv2, TokenEncoder
from find_those_polyps.baselines.gastronet import GastroNetDINOv2
from find_those_polyps.baselines.gastronet_resnet import GastroNetResNet50
from find_those_polyps.baselines.handcrafted import ColourTexture
from find_those_polyps.baselines.imagenet_ssl import (
    DINOResNet50,
    DINOViT,
    MAEViT,
    MoCoV3ViT,
    SelfSupervisedViT,
)
from find_those_polyps.baselines.resnet import (
    ImageNetResNet,
    ImageNetResNet50,
    RandomResNet50,
    ResNet50Encoder,
)

__all__ = [
    "BiomedCLIP",
    "ColourTexture",
    "DINOResNet50",
    "DINOViT",
    "DINOv2",
    "GastroNetDINOv2",
    "GastroNetResNet50",
    "ImageNetResNet",
    "ImageNetResNet50",
    "ImageNetViT",
    "MAEViT",
    "MoCoV3ViT",
    "RandomResNet50",
    "RandomViT",
    "ResNet50Encoder",
    "SelfSupervisedViT",
    "TokenEncoder",
]
