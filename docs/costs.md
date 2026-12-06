# Costs

A score means more next to what it cost. This page lists, for every encoder on the leaderboard and
in the queue, what its pretraining consumed and what one image costs to encode. Costs are counted
in images, epochs and operations rather than timed, since timings depend on the machine. Where a
paper reports the compute of its pretraining, it is quoted with its hardware.

## Encoding

Parameters and multiply accumulate operations (MACs) per image are counted from the network itself
by `uv run polyps-cost`, with the FLOP counter of PyTorch on one black image at the input size of
the encoder. They are recorded in [`results/costs.csv`](../results/costs.csv), which the summary of
the leaderboard reads. Attention is counted in its plain form of matrix products, since the counter
does not see inside the fused kernels. A vision transformer pays for the square of its tokens in
attention, so its operations grow faster than four times when the input side doubles, while those
of a convolutional network grow exactly four times.

| Network | Encoders | Parameters | MACs at 224 px | MACs at 448 px |
|---|---|---|---|---|
| ResNet-50 | `random-resnet50`, `imagenet-resnet50`, `imagenet-dino-resnet50`, `gastronet-resnet50` | 23.5 M | 4.09 G | 16.35 G |
| ViT-B/16 | `imagenet-deit3-vitb16`, `imagenet-dino-vitb16`, `imagenet-mae-vitb16`, `imagenet-mocov3-vitb16`, `biomedclip-vitb16` | 85.8 M | 17.56 G | 78.49 G |
| ViT-B/14 | `dinov2-vitb14` | 85.7 M | 23.16 G | 106.89 G |
| Colour and texture | `colour-texture` | 0 | 0.002 G | not run |

The position embeddings of a vision transformer are resized to its input, which adds about half a
million parameters at 448 pixels. Classifier and projection heads are left out, since no encoder
runs them.

The handcrafted colour and texture features have no parameters, and their few matrix products are
all the counter sees, so their cost is a lower bound.

## Pretraining

| Encoder | Data | Images | Supervision | Schedule | Compute reported | Initialization |
|---|---|---|---|---|---|---|
| `random-resnet50` | none | 0 | none | none | none | He initialization |
| `colour-texture` | none | 0 | none | none | none | no learning |
| `imagenet-resnet50` | ImageNet-1k | 1.28 M | class labels | 600 epochs, batch 1024 | 8 GPUs, hours not reported | random |
| `imagenet-deit3-vitb16` | ImageNet-1k | 1.28 M | class labels | 800 epochs at 192 px, batch 2048, then 20 at 224 px, batch 512 | 8 GPUs, hours not reported | random |
| `imagenet-dino-resnet50` | ImageNet-1k | 1.28 M | none | 800 epochs, batch 4080 | 80 GPUs, hours not reported | random |
| `imagenet-dino-vitb16` | ImageNet-1k | 1.28 M | none | 400 epochs, batch 1024 | 32 GPUs, hours not reported | random |
| `imagenet-mae-vitb16` | ImageNet-1k | 1.28 M | none | 1600 epochs, batch 4096 | not reported for ViT-B | random |
| `imagenet-mocov3-vitb16` | ImageNet-1k | 1.28 M | none | 300 epochs, batch 4096 | 6.3 hours on 256 TPU v3 for the original TensorFlow run | random |
| `dinov2-vitb14` | LVD-142M | 142 M | none | 625 k iterations, batch 2048 | 5,300 A100 hours, after 22,016 for the ViT-g/14 teacher | distilled from ViT-g/14 |
| `biomedclip-vitb16` | PMC-15M | 15.3 M pairs | captions | 32 epochs, batch 4096 | up to 16 A100 or V100, hours not reported | ImageNet ViT-B/16 |
| `gastronet-resnet50` | GastroNet-5M | 4.8 M | none | not reported, a month of training | not reported | random, see below |
| `gastronet-dinov2-vitb14` | GastroNet-5M | 4.8 M | none | not reported | not reported | not reported |
| endossl ViT-B/16 | private colonoscopy | 2.2 M polyp crops | none | 200 epochs, batch 1024 | 16 TPUs, hours not reported | not reported |
| EndoViT | Endo700k laparoscopy | 0.74 M | none | 15 epochs, batch 256 | 1 A40, hours not reported | ImageNet-1k MAE ViT-B/16 |
| Endo-FM | endoscopy video clips | 5.0 M frames | none | 30 epochs, batch 12 clips | 4 GPUs, hours not reported | SVT on Kinetics-400, from ImageNet-1k DINO |
| EndoVLM | GI endoscopy exams | 18.6 M | reports | 100 epochs, batch 96 | A800 GPUs, hours not reported | DINOv3 ViT-B/16, not stated in the paper |

Epochs are not comparable across rows. The torchvision ResNet-50 repeats every image four times
per epoch, the self supervised methods see several crops of each image per step, and MAE encodes
only a quarter of the patches.

### ImageNet exposure

The supervised ResNet-50 and DeiT III saw the images and labels of ImageNet-1k, the four self
supervised ImageNet encoders its images only, so the comparisons among them isolate the
supervision. LVD-142M contains ImageNet-22k and images retrieved around ImageNet-1k. BiomedCLIP
starts from an ImageNet ViT-B/16 whose variant is not stated. EndoViT and Endo-FM inherit
ImageNet-1k images through their initialization. GastroNet released two ResNet-50 trained with
DINO, one from random weights and one from the Billion scale weights of Yalniz et al. (2019), which
were fine tuned on ImageNet-1k labels. Only the first is free of ImageNet, and it is the one behind
the `gastronet-resnet50` rows. Its convolution weights share no structure with the Billion scale
ones, a cosine similarity of at most 0.011 in absolute value in every layer compared, the same as
with unrelated ResNet-50, where training from a starting point would leave a clear trace.

## Sources

Each number above comes from these documents. Totals marked as products, such as a global batch
from the batch per GPU and the number of GPUs, are plain arithmetic on reported numbers.

- torchvision ResNet-50 `IMAGENET1K_V2`: the recipe in the PyTorch blog post
  [How to Train State-Of-The-Art Models Using TorchVision's Latest Primitives](https://pytorch.org/blog/how-to-train-state-of-the-art-models-using-torchvision-latest-primitives/),
  8 GPUs of 128 images for 600 epochs with repeated augmentation.
- DeiT III: the training commands of
  [README_revenge.md](https://github.com/facebookresearch/deit/blob/main/README_revenge.md), 8 GPUs
  of 256 images for 800 epochs at 192 pixels, then 8 of 64 for 20 epochs at 224, and
  [Touvron et al. (2022)](https://arxiv.org/abs/2204.07118).
- DINO ResNet-50 and ViT-B/16: the `args.txt` of each checkpoint in
  [facebookresearch/dino](https://github.com/facebookresearch/dino), 80 GPUs of 51 images and 32 GPUs
  of 32 images, and [Caron et al. (2021)](https://arxiv.org/abs/2104.14294).
- MAE ViT-B/16: Table 3 and Table 8 of [He et al. (2022)](https://arxiv.org/abs/2111.06377).
- MoCo v3 ViT-B/16: the README and CONFIG.md of
  [facebookresearch/moco-v3](https://github.com/facebookresearch/moco-v3) and Section 6 of
  [Chen et al. (2021)](https://arxiv.org/abs/2104.02057). The released PyTorch weights were trained
  on 64 GPUs for which no hours are reported.
- DINOv2: Tables 14 to 16 of [Oquab et al. (2024)](https://arxiv.org/abs/2304.07193) and the hours
  of the [model card](https://github.com/facebookresearch/dinov2/blob/main/MODEL_CARD.md).
- BiomedCLIP: the supplementary tables of [Zhang et al. (2025)](https://arxiv.org/abs/2303.00915),
  whose first preprint gave 40 epochs instead of 32.
- GastroNet: Sections 3 and 5 of [Boers et al. (2024)](https://doi.org/10.1016/j.media.2024.103298),
  which report 5,014,174 images, and the
  [release page](https://cortex.thetavision.nl/dataset-provider/listing/2/), which reports
  4,820,653. Neither gives the schedule, and the recipe of the DINOv2 model is in Jong et al.
  (2025), not read here.
- endossl: Section 4 and supplementary Table 4 of
  [Hirsch et al. (2023)](https://arxiv.org/abs/2308.12394).
- EndoViT: Section 2 of [Batic et al. (2024)](https://pmc.ncbi.nlm.nih.gov/articles/PMC11178556/)
  and the dataset table of [its repository](https://github.com/DominikBatic/EndoViT).
- Endo-FM: Section 2.3 and Table 1 of [Wang et al. (2023)](https://arxiv.org/abs/2306.16741).
- EndoVLM: Section 3 of [Yi et al. (2026)](https://arxiv.org/abs/2608.04472) and the README of
  [its repository](https://github.com/Scatteredrain/EndoVLM).
