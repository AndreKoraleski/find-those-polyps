"""Other sizes of the DINOv2, DeiT III and ImageNet ResNet references, for the size sweeps.

The reference encoders take their size and input size as arguments, which the command line cannot
pass, so these factories fix them. Each size but the DINOv2 ViT-g/14, which has no results yet, is
evaluated on every task at 224 pixels and on the dense tasks at 448 pixels, as the ViT-B are.

```bash
uv run polyps-evaluate encoders/sizes.py:dinov2_s encoders/sizes.py:dinov2_l
uv run polyps-evaluate encoders/sizes.py:dinov2_s_448 encoders/sizes.py:dinov2_l_448 \
    --tasks "seg/*" "det/*"
```

The weights of `DINOv2` and `ImageNetViT` were released by Meta under the Apache License 2.0 and
are served by timm, and those of `ImageNetResNet` are the torchvision ImageNet weights also used by
`ImageNetResNet50`.
"""

from find_those_polyps.baselines import DINOv2, ImageNetResNet, ImageNetViT


def dinov2_s() -> DINOv2:
    """DINOv2 ViT-S/14, named `dinov2-vits14`."""
    return DINOv2("small")


def dinov2_s_448() -> DINOv2:
    """DINOv2 ViT-S/14 for inputs of 448 pixels, named `dinov2-vits14-448`."""
    return DINOv2("small", image_size=448)


def dinov2_l() -> DINOv2:
    """DINOv2 ViT-L/14, named `dinov2-vitl14`."""
    return DINOv2("large")


def dinov2_l_448() -> DINOv2:
    """DINOv2 ViT-L/14 for inputs of 448 pixels, named `dinov2-vitl14-448`."""
    return DINOv2("large", image_size=448)


def dinov2_g() -> DINOv2:
    """DINOv2 ViT-g/14, named `dinov2-vitg14`."""
    return DINOv2("giant")


def dinov2_g_448() -> DINOv2:
    """DINOv2 ViT-g/14 for inputs of 448 pixels, named `dinov2-vitg14-448`."""
    return DINOv2("giant", image_size=448)


def deit3_s() -> ImageNetViT:
    """DeiT III ViT-S/16, named `imagenet-deit3-vits16`."""
    return ImageNetViT("small")


def deit3_s_448() -> ImageNetViT:
    """DeiT III ViT-S/16 for inputs of 448 pixels, named `imagenet-deit3-vits16-448`."""
    return ImageNetViT("small", image_size=448)


def deit3_m() -> ImageNetViT:
    """DeiT III ViT-M/16, named `imagenet-deit3-vitm16`."""
    return ImageNetViT("medium")


def deit3_m_448() -> ImageNetViT:
    """DeiT III ViT-M/16 for inputs of 448 pixels, named `imagenet-deit3-vitm16-448`."""
    return ImageNetViT("medium", image_size=448)


def deit3_l() -> ImageNetViT:
    """DeiT III ViT-L/16, named `imagenet-deit3-vitl16`."""
    return ImageNetViT("large")


def deit3_l_448() -> ImageNetViT:
    """DeiT III ViT-L/16 for inputs of 448 pixels, named `imagenet-deit3-vitl16-448`."""
    return ImageNetViT("large", image_size=448)


def deit3_h() -> ImageNetViT:
    """DeiT III ViT-H/14, named `imagenet-deit3-vith14`."""
    return ImageNetViT("huge")


def deit3_h_448() -> ImageNetViT:
    """DeiT III ViT-H/14 for inputs of 448 pixels, named `imagenet-deit3-vith14-448`."""
    return ImageNetViT("huge", image_size=448)


def resnet18() -> ImageNetResNet:
    """ImageNet ResNet-18, named `imagenet-resnet18`."""
    return ImageNetResNet(18)


def resnet18_448() -> ImageNetResNet:
    """ImageNet ResNet-18 for inputs of 448 pixels, named `imagenet-resnet18-448`."""
    return ImageNetResNet(18, image_size=448)


def resnet34() -> ImageNetResNet:
    """ImageNet ResNet-34, named `imagenet-resnet34`."""
    return ImageNetResNet(34)


def resnet34_448() -> ImageNetResNet:
    """ImageNet ResNet-34 for inputs of 448 pixels, named `imagenet-resnet34-448`."""
    return ImageNetResNet(34, image_size=448)


def resnet101() -> ImageNetResNet:
    """ImageNet ResNet-101, named `imagenet-resnet101`."""
    return ImageNetResNet(101)


def resnet101_448() -> ImageNetResNet:
    """ImageNet ResNet-101 for inputs of 448 pixels, named `imagenet-resnet101-448`."""
    return ImageNetResNet(101, image_size=448)


def resnet152() -> ImageNetResNet:
    """ImageNet ResNet-152, named `imagenet-resnet152`."""
    return ImageNetResNet(152)


def resnet152_448() -> ImageNetResNet:
    """ImageNet ResNet-152 for inputs of 448 pixels, named `imagenet-resnet152-448`."""
    return ImageNetResNet(152, image_size=448)
