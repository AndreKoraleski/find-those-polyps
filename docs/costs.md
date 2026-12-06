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
| ViT-B/16 | `random-vitb16`, `imagenet-deit3-vitb16`, `imagenet-dino-vitb16`, `imagenet-mae-vitb16`, `imagenet-mocov3-vitb16`, `biomedclip-vitb16` | 85.8 M | 17.56 G | 78.49 G |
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
| `random-vitb16` | none | 0 | none | none | none | timm initialization |
| `colour-texture` | none | 0 | none | none | none | no learning |
| `imagenet-resnet50` | ImageNet-1k | 1.28 M | class labels | 600 epochs at 176 px, batch 1024 | 4 GPUs, hours not reported | random |
| `imagenet-deit3-vitb16` | ImageNet-1k | 1.28 M | class labels | 800 epochs at 192 px, batch 2048, then 20 at 224 px, batch 512 | 8 GPUs, hours not reported | random |
| `imagenet-dino-resnet50` | ImageNet-1k | 1.28 M | none | 800 epochs, batch 4080 | 80 GPUs, hours not reported | random |
| `imagenet-dino-vitb16` | ImageNet-1k | 1.28 M | none | 400 epochs, batch 1024 | 32 GPUs, hours not reported | random |
| `imagenet-mae-vitb16` | ImageNet-1k | 1.28 M | none | 1600 epochs, batch 4096 | not reported for ViT-B | random |
| `imagenet-mocov3-vitb16` | ImageNet-1k | 1.28 M | none | 300 epochs, batch 4096 | 64 GPUs, hours not reported, 6.3 hours on 256 TPU v3 for the paper's TensorFlow runs | random, patch projection left random and frozen |
| `dinov2-vitb14` | LVD-142M | 142 M | none | 625 k iterations, batch 2048 | 5,300 A100 hours, after 22,016 for the ViT-g/14 teacher | distilled from ViT-g/14 |
| `biomedclip-vitb16` | PMC-15M | 13.9 M of 15.3 M pairs | captions | 32 epochs, batch 4096 | up to 16 A100 or V100, hours not reported | ImageNet ViT-B/16 |
| `gastronet-resnet50` | GastroNet-5M | 5.0 M | none | 200 epochs at 224 px, batch 320 | 8 RTX 2080 Ti, about a month for the study, not given per model | random, see below |
| `gastronet-dinov2-vitb14` | GastroNet-5M | 4.8 M | none | 100 epochs at 336 px, batch 592 | 4 H100 for 3 weeks | random |
| endossl ViT-B/16 | private colonoscopy | 2.2 M polyp crops | none | 200 epochs, batch 1024 | 16 TPUs, hours not reported | not stated, ImageNet-1k DINO ViT-B/16 by its weights |
| EndoViT | Endo700k laparoscopy | 0.74 M | none | 15 epochs, batch 256 | 1 A40, hours not reported | ImageNet-1k MAE ViT-B/16 |
| Endo-FM | endoscopy video clips | 5.0 M frames | none | 31 epochs of a 100 epoch cosine, batch 12 clips | 20.4 hours on 4 GPUs | SVT on Kinetics-400, ImageNet-1k DINO claimed |
| EndoVLM | GI endoscopy exams | 18.6 M | reports | 100 epochs, batch 96 | A800 GPUs, hours not reported | not stated, DINOv3 architecture, start unverified |

Epochs are not comparable across rows. The self supervised methods see several crops of each
image per step, and MAE encodes only a quarter of the patches. The torchvision ResNet-50 and DeiT
III use repeated augmentation, four and three copies of each image in a batch, but their sampler
cuts every epoch back to the size of the dataset, so an epoch still costs about 1.28 M images and
holds only a quarter or a third of the distinct images.

### ImageNet exposure

The supervised ResNet-50 and DeiT III saw the images and labels of ImageNet-1k, the four self
supervised ImageNet encoders its images only, so the comparisons among them isolate the
supervision. LVD-142M contains ImageNet-22k and images retrieved around ImageNet-1k. BiomedCLIP
starts from an ImageNet ViT-B/16 whose variant is not stated. EndoViT and the endossl ViT-B/16
inherit ImageNet-1k images through their initialization, which their weights still resemble.
Endo-FM claims them through SVT, but its weights keep no trace of the ImageNet DINO ViT-B/16. The
page on [how each encoder was trained](encoders.md) gives the evidence. GastroNet released two
ResNet-50 trained with DINO, one from random weights and one from the Billion scale weights of
Yalniz et al. (2019), which were fine tuned on ImageNet-1k labels. Only the first is free of
ImageNet, and it is the one behind the `gastronet-resnet50` rows. Its convolution weights share no
structure with the Billion scale ones, a cosine similarity of at most 0.011 in absolute value in
every layer compared, the same as with unrelated ResNet-50, where training from a starting point
would leave a clear trace.

## Sources

Each number above comes from these documents. Totals marked as products, such as a global batch
from the batch per GPU and the number of GPUs, are plain arithmetic on reported numbers.

- torchvision ResNet-50 `IMAGENET1K_V2`: the recipe in the PyTorch blog post
  [How to Train State-Of-The-Art Models Using TorchVision's Latest Primitives](https://pytorch.org/blog/how-to-train-state-of-the-art-models-using-torchvision-latest-primitives/),
  and the [recipe comment](https://github.com/pytorch/vision/issues/3995#issuecomment-1013906621)
  linked from the weights, 600 epochs at 176 pixels with repeated augmentation. The recipe is
  written for 8 GPUs of 128 images, but the released weights were trained on 4 GPUs of 256, the
  same batch of 1024.
- DeiT III: the training commands of
  [README_revenge.md](https://github.com/facebookresearch/deit/blob/main/README_revenge.md), 8 GPUs
  of 256 images for 800 epochs at 192 pixels, then 8 of 64 for 20 epochs at 224, and
  [Touvron et al. (2022)](https://arxiv.org/abs/2204.07118).
- DINO ResNet-50 and ViT-B/16: the `args.txt` of each checkpoint in
  [facebookresearch/dino](https://github.com/facebookresearch/dino), 80 GPUs of 51 images and 32 GPUs
  of 32 images, and [Caron et al. (2021)](https://arxiv.org/abs/2104.14294). The ResNet-50 was
  trained with LARS, the ViT-B/16 with AdamW.
- MAE ViT-B/16: Table 3 and Table 8 of [He et al. (2022)](https://arxiv.org/abs/2111.06377).
- MoCo v3 ViT-B/16: the README and CONFIG.md of
  [facebookresearch/moco-v3](https://github.com/facebookresearch/moco-v3) and Section 6 of
  [Chen et al. (2021)](https://arxiv.org/abs/2104.02057). The released PyTorch weights were trained
  on 64 GPUs for which no hours are reported.
- DINOv2: Tables 14 to 16 of [Oquab et al. (2024)](https://arxiv.org/abs/2304.07193) and the hours
  of the [model card](https://github.com/facebookresearch/dinov2/blob/main/MODEL_CARD.md).
- BiomedCLIP: the supplementary tables of [Zhang et al. (2025)](https://arxiv.org/abs/2303.00915),
  whose first preprint gave 40 epochs instead of 32, and Table 1 of that preprint, which keeps
  13.9 M pairs for training. The checkpoint on Hugging Face was replaced on 2024-01-14, and the
  pinned revision serves the replacement. Its first upload was the `epoch_32.pt` of an OpenCLIP run
  started on 2022-11-08. Whether the replacement was retrained is not stated.
- GastroNet ResNet-50: Sections 3 and 5 of [Boers et al. (2024)](https://doi.org/10.1016/j.media.2024.103298),
  which report 5,014,174 images, and supplement A and Table 1 of that paper, which give the
  schedule and the hardware. The month of training in its Discussion covers the study, not one
  model.
- GastroNet DINOv2: the supplement of
  [Jong et al. (2025)](https://doi.org/10.1053/j.gastro.2025.07.030), 148 images on each of 4 GPUs,
  trained from scratch, and the
  [release page](https://cortex.thetavision.nl/dataset-provider/listing/2/), which reports
  4,820,653 images.
- endossl: Section 4 and supplementary Table 4 of
  [Hirsch et al. (2023)](https://arxiv.org/abs/2308.12394). The paper does not state the
  initialization of the released models, and the ImageNet-1k DINO start of the ViT-B/16 is read from
  its weights, as [encoders.md](encoders.md#endossl) explains.
- EndoViT: Section 2 of [Batic et al. (2024)](https://pmc.ncbi.nlm.nih.gov/articles/PMC11178556/)
  and the dataset table of [its repository](https://github.com/DominikBatic/EndoViT).
- Endo-FM: Section 2.3 and Tables 1 and 2 of [Wang et al. (2023)](https://arxiv.org/abs/2306.16741),
  and the arguments stored in the released checkpoint, which stopped after 31 epochs of a 100 epoch
  schedule where the paper reports 30 epochs.
- EndoVLM: Section 3 of [Yi et al. (2026)](https://arxiv.org/abs/2608.04472) and the README of
  [its repository](https://github.com/Scatteredrain/EndoVLM).
