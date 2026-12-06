# Encoders

A frozen encoder is the product of its pretraining, so a score is read next to how the network was
trained. This page records, for every encoder on the leaderboard, the method, the data, the
starting weights and the schedule of the released checkpoint, as far as its papers, repositories
and weights show them. What each one costs to encode and to pretrain is in [costs.md](costs.md),
and what the team's own pretraining reads is in [pretraining.md](pretraining.md).

Every fact comes from a source listed at the end. Where a paper and its released checkpoint
disagree, the checkpoint wins, and the notes by family say how the disagreement was settled. What
no source settles is marked unverified.

## Summary

One row per network. Results at another input size share the row of the network, under a name
that carries the size: every network but `colour-texture` has a `-448` variant, the DeiT III and DINO ViT-B/16 a `-512`
one, and the DINOv2 ViT-B/14 a `-392` one. The variants resample the position embeddings and
change nothing else. Parameters and multiply accumulate operations (MACs) per image at 224 pixels
are read from [`results/costs.csv`](../results/costs.csv). Those of the endossl networks were counted
on the architecture with random weights, and their parameters match the released checkpoints.

ImageNet exposure says what the checkpoint saw of ImageNet, in its own training or through its
starting weights: labels, images only, or none.

| Encoder | Architecture | Method | Supervision | Pretraining data | Initialization | ImageNet exposure | Schedule | Compute reported | Parameters | MACs at 224 px | Weights licence | Citation |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `random-resnet50` | ResNet-50 | none | none | none | He initialization, seed 0 | none | none | none | 23.5 M | 4.09 G | none | `he2016` |
| `random-vitb16` | ViT-B/16 | none | none | none | timm initialization, seed 0 | none | none | none | 85.8 M | 17.56 G | none | `dosovitskiy2021` |
| `colour-texture` | colour histograms and statistics, gradient orientation, local binary patterns | no learning | none | none | none | none | none | none | 0 | 0.002 G | none | none |
| `imagenet-resnet18` | ResNet-18 | classification, cross entropy | labels | ImageNet-1k, 1.28 M | random | labels | 90 epochs at 224 px, batch 256, step decay | not reported | 11.2 M | 1.81 G | none stated, BSD 3-Clause code | `he2016`, `torchvision2016` |
| `imagenet-resnet34` | ResNet-34 | classification, cross entropy | labels | ImageNet-1k, 1.28 M | random | labels | 90 epochs at 224 px, batch 256, step decay | not reported | 21.3 M | 3.66 G | none stated, BSD 3-Clause code | `he2016`, `torchvision2016` |
| `imagenet-resnet50` | ResNet-50 V1.5 | classification, label smoothing, mixup and CutMix | labels | ImageNet-1k, 1.28 M | random | labels | 600 epochs at 176 px, batch 1024, repeated augmentation | 4 GPUs, hours not reported | 23.5 M | 4.09 G | none stated, BSD 3-Clause code | `he2016`, `vryniotis2021` |
| `imagenet-resnet101` | ResNet-101 V1.5 | as the ResNet-50 | labels | ImageNet-1k, 1.28 M | random | labels | 600 epochs at 224 px, batch 1024, no repeated augmentation | GPUs unverified, hours not reported | 42.5 M | 7.80 G | none stated, BSD 3-Clause code | `he2016`, `vryniotis2021` |
| `imagenet-resnet152` | ResNet-152 V1.5 | as the ResNet-50 | labels | ImageNet-1k, 1.28 M | random | labels | 600 epochs at 224 px, batch 1024, no repeated augmentation | GPUs unverified, hours not reported | 58.1 M | 11.51 G | none stated, BSD 3-Clause code | `he2016`, `vryniotis2021` |
| `imagenet-deit3-vits16` | ViT-S/16 | classification, binary cross entropy, no distillation | labels | ImageNet-1k, 1.28 M | random | labels | 800 epochs at 224 px, batch 2048 | 8 GPUs, hours not reported | 21.7 M | 4.60 G | Apache 2.0 | `touvron2022` |
| `imagenet-deit3-vitm16` | ViT-M/16 | classification, recipe unpublished | labels | ImageNet-1k, 1.28 M | unverified | labels | unverified | not reported | 38.3 M | 7.99 G | Apache 2.0 | `touvron2022` |
| `imagenet-deit3-vitb16` | ViT-B/16 | classification, binary cross entropy, no distillation | labels | ImageNet-1k, 1.28 M | random | labels | 800 epochs at 192 px, batch 2048, then 20 at 224 px, batch 512 | 8 GPUs, hours not reported | 85.8 M | 17.56 G | Apache 2.0 | `touvron2022` |
| `imagenet-deit3-vitl16` | ViT-L/16 | as the ViT-B/16 | labels | ImageNet-1k, 1.28 M | random | labels | 800 epochs at 192 px, then 20 at 224 px | 32 GPUs, then 8, hours not reported | 303.3 M | 61.55 G | Apache 2.0 | `touvron2022` |
| `imagenet-deit3-vith14` | ViT-H/14 | as the ViT-B/16 | labels | ImageNet-1k, 1.28 M | random | labels | 800 epochs at 160 px, then 20 at 224 px | 32 GPUs, then 16, hours not reported | 630.8 M | 167.29 G | Apache 2.0 | `touvron2022` |
| `imagenet-dino-resnet50` | ResNet-50 | DINO self distillation | none | ImageNet-1k, 1.28 M | random | images only | 800 epochs, 2 crops at 224 px and 6 at 96, batch 4080, LARS | 80 GPUs, hours not reported | 23.5 M | 4.09 G | Apache 2.0 | `caron2021` |
| `imagenet-dino-vitb16` | ViT-B/16 | DINO self distillation | none | ImageNet-1k, 1.28 M | random | images only | 400 epochs, 2 crops at 224 px and 10 at 96, batch 1024, AdamW | 32 GPUs, hours not reported | 85.8 M | 17.56 G | Apache 2.0 | `caron2021` |
| `imagenet-mae-vitb16` | ViT-B/16 | masked autoencoder, 75 % of patches hidden | none | ImageNet-1k, 1.28 M | random | images only | 1600 epochs at 224 px, batch 4096 | not reported for ViT-B | 85.8 M | 17.56 G | CC BY-NC 4.0 | `he2022` |
| `imagenet-mocov3-vitb16` | ViT-B/16, fixed sine cosine positions | contrastive, momentum encoder | none | ImageNet-1k, 1.28 M | random, patch projection left random and frozen | images only | 300 epochs, 2 crops at 224 px, batch 4096 | 64 GPUs, hours not reported | 85.8 M | 17.56 G | CC BY-NC 4.0 | `chen2021` |
| `dinov2-vits14` | ViT-S/14 | DINO and iBOT losses with KoLeo, distilled from a ViT-g/14 | none | LVD-142M, 142 M curated web images | random, distilled from a frozen ViT-g/14 trained from scratch | images only, ImageNet-22k and retrieval around ImageNet-1k | 625 k iterations at batch 2048, crops at 224 and 98 px, then 518 px | 4,500 A100 hours, plus 22,016 for the teacher | 21.6 M | 6.12 G | Apache 2.0 | `oquab2024` |
| `dinov2-vitb14` | ViT-B/14 | as the ViT-S/14 | none | LVD-142M, 142 M | as the ViT-S/14 | as the ViT-S/14 | as the ViT-S/14 | 5,300 A100 hours, plus the teacher | 85.7 M | 23.16 G | Apache 2.0 | `oquab2024` |
| `dinov2-vitl14` | ViT-L/14 | as the ViT-S/14 | none | LVD-142M, 142 M | as the ViT-S/14 | as the ViT-S/14 | as the ViT-S/14 | 8,000 A100 hours, plus the teacher | 303.2 M | 81.01 G | Apache 2.0 | `oquab2024` |
| `biomedclip-vitb16` | ViT-B/16 | CLIP image and text contrast | captions | PMC-15M, 13.9 M training pairs of 15.3 M | an ImageNet ViT-B/16, checkpoint not named | through initialization, variant unverified | 32 epochs at 224 px, batch 4096 | up to 16 A100 or V100, hours not reported | 85.8 M | 17.56 G | MIT, research use only per the model card | `zhang2025` |
| `endossl-colon-vits16` | ViT-S/16 | Masked Siamese Networks | none | 2.2 M polyp crops from 13,979 private colonoscopy videos, 6 centres | unverified | unverified | 200 epochs at 224 px, batch 1024 | 16 TPUs, hours not reported | 21.7 M | 4.60 G | BSD 3-Clause | `hirsch2023` |
| `endossl-colon-vitb16` | ViT-B/16 | Masked Siamese Networks | none | as the ViT-S/16 | ImageNet-1k DINO ViT-B/16, found in the weights | images only | 200 epochs at 224 px, batch 1024 | 16 TPUs, hours not reported | 85.8 M | 17.56 G | BSD 3-Clause | `hirsch2023` |
| `endossl-colon-vitl16` | ViT-L/16 | Masked Siamese Networks | none | as the ViT-S/16 | unverified | unverified | 200 epochs at 224 px, batch 1024 | 16 TPUs, hours not reported | 303.3 M | 61.55 G | BSD 3-Clause | `hirsch2023` |
| `endovit-vitb16` | ViT-B/16 | masked autoencoder, 75 % of patches hidden | none | Endo700k, 743,724 frames of 9 public laparoscopic and robotic surgery sets | ImageNet-1k MAE ViT-B/16 | images only | 15 epochs at 224 px, batch 256 | 1 A40, hours not reported | 85.8 M | 17.56 G | Apache 2.0, Hugging Face tag only | `batic2024` |
| `endofm-vitb16` | video ViT-B/16 with divided space and time attention, run on single frames | SVT video self distillation | none | 32,896 clips, 5.0 M frames, 6 public sets and one Shanghai hospital | SVT ViT-B on Kinetics-400 | claimed through SVT, not found in the weights | 31 epochs of a 100 epoch cosine, batch 12 clips, crops at 224 and 96 px | 20.4 hours on 4 GPUs | 121.3 M | 24.50 G | none stated, Apache 2.0 code | `wang2023` |
| `endovlm-vitb16` | DINOv3 ViT-B/16, 4 registers, rotary positions | image set and report contrast, with masked autoencoding | reports | 18.6 M images of 348 K private gastroscopy and colonoscopy exams, 2 centres | not stated, unverified | none found in the weights | 100 epochs at 224 px, batch 96 exams | A800 GPUs, hours not reported | 85.6 M | 17.93 G | DINOv3 License | `yi2026` |
| `gastronet-resnet50` | ResNet-50 | DINO self distillation | none | GastroNet-5M, 5,014,174 images of 8 Dutch hospitals | random | none | 200 epochs at 224 px, batch 320 | 8 RTX 2080 Ti, about a month, not given per model | 23.5 M | 4.09 G | Cortex usage agreement, CC BY-NC-ND 4.0 on Hugging Face in 2024 | `boers2024`, `jong2025` |

Within a family the rows share their data, so comparisons inside a family isolate the
architecture and the recipe, with the exceptions in the notes below. The supervised and self supervised ImageNet rows share the
images, so comparisons across them isolate the supervision. Epochs and batches are not comparable
across methods, as [costs.md](costs.md#pretraining) explains. The GastroNet DINOv2 ViT-B/14 of Jong
et al. (2025) is wrapped as `gastronet-dinov2-vitb14` but has no results yet.

## Notes by family

Only the points that change how a result reads are kept here: what a checkpoint saw, where it
started, and where the released recipe departs from the paper.

### Supervised ImageNet

The torchvision ResNets are not one recipe across depths. The ResNet-18 and ResNet-34 are the
`IMAGENET1K_V1` weights of 2017, trained for 90 epochs with a step schedule, while the ResNet-50,
ResNet-101 and ResNet-152 are `IMAGENET1K_V2` weights trained for 600 epochs with a modern recipe.
Within the V2 weights, the ResNet-50 was trained at 176 pixels with repeated augmentation, and the
ResNet-101 and ResNet-152 at 224 pixels without it, as the
[recipe thread](https://github.com/pytorch/vision/issues/3995) records. A depth sweep over these
networks therefore also sweeps the recipe between 34 and 50 layers. The V2 checkpoints are the
best epoch on the ImageNet validation set, not the last one.

The released DeiT III weights are the 800 epoch runs of
[README_revenge.md](https://github.com/facebookresearch/deit/blob/main/README_revenge.md), not the
400 epochs of the paper's default recipe. The resolution of pretraining differs by size: the ViT-S
trained at 224 pixels throughout, the ViT-B and ViT-L at 192 then 224, and the ViT-H at 160 then
224, given as 154 in the paper with the same 11 by 11 grid. The ViT-M appeared in the README three
months after the paper, with no training command, so everything about its training beyond the data
and labels is unverified.

### Self supervised ImageNet

The MoCo v3 checkpoint is the PyTorch rerun of
[facebookresearch/moco-v3](https://github.com/facebookresearch/moco-v3) on 64 GPUs, not the
TensorFlow runs of the paper. It was trained with the patch projection frozen at its random
initialization, so every patch token starts from a random linear projection of the pixels, which
weighs on dense probes. We load its query encoder, the one its linear probe of 76.7 uses.

The MAE weights are the TensorFlow model of the paper converted to PyTorch, and are taken to be the
1600 epoch run of its Table 3, which the README does not restate next to the file. The DINO
ResNet-50 followed its own recipe, with LARS and a batch of 4080, not the AdamW recipe the paper
describes for its ViT-S. The 400 epochs of the DINO ViT-B/16 are stated only in the `args.txt` and
the log of its checkpoint.

### DINOv2

The ViT-S/14, ViT-B/14 and ViT-L/14 were not trained from scratch but distilled from a frozen
ViT-g/14, and the released weights are an exponential moving average of each student. LVD-142M
was built without labels, but it holds the 14.2 M images of ImageNet-22k as they are, and 41 M
images retrieved with the ImageNet-1k training images as queries, so these encoders saw ImageNet
images and images close to them. The curation embedding was itself trained on ImageNet-22k. Table
17 of the paper gives the distilled ViT-B/14 18 blocks, but the checkpoint has 12. The weights were
released under CC BY-NC 4.0 and moved to Apache 2.0 on 2023-08-31.

### BiomedCLIP

The vision tower starts from "ImageNet-pretrained weights" whose checkpoint the papers do not name.
The run trained the timm `vit_base_patch16_224`, whose default weights in late 2022 were pretrained
on ImageNet-21k and fine tuned on ImageNet-1k labels, so BiomedCLIP may carry ImageNet labels as
well as images, unverified. The authors report that this start did not lower the validation loss
against random weights and kept it for steadier downstream results. The recipe changed between
preprint versions, from 40 epochs with a batch growing to 64k in the first to 32 epochs at 4k from
the second on. The checkpoint on Hugging Face was replaced on 2024-01-14, two days before the
second version, and our pinned revision serves the replacement. Whether it was retrained is not
stated. PMC-15M documents no image level provenance, so figures from the papers of benchmark
datasets may be among its images.

### Endossl

The colonoscopy encoders never saw a full frame. A polyp detector boxed the frames of 13,979
videos and only the boxes were kept, 2.2 M polyp crops, which matters for landmark, cleansing and
segmentation tasks. The paper does not say how the released models were initialized, but its
ablations use an ImageNet-1k DINO start by default, and the released ViT-B/16 keeps a clear trace of
the DINO ViT-B/16: a positive cosine similarity on all 49 weight matrices compared, 0.27 on
average and 0.76 on the patch embedding, against 0.00 to the MAE, DeiT III, MoCo v3 and BiomedCLIP
ViT-B/16. So the ViT-B/16 saw ImageNet-1k images without labels. The ViT-S/16 could not be compared,
and no DINO ViT-L/16 exists, so their starts are unverified. The README calls its colonoscopy
results accuracy, while the paper reports them as macro F1.

### EndoViT

EndoViT is a laparoscopic and robotic surgery model, and none of its pretraining images is from
flexible GI endoscopy. It continues the ImageNet-1k MAE ViT-B/16, encoder and decoder, which the
checkpoint records as its starting point and which it still resembles, a cosine similarity of 0.79
on average. The Hugging Face file is the segmentation variant, which leaves out the validation and
test videos of CholecSeg8k, stored after its 15th epoch. Its configuration warms up for 1 epoch
with a layer decay of 0.75, where the paper gives 3 epochs and 0.65.

### Endo-FM

Endo-FM was pretrained on endoscopy videos that include the HyperKvasir videos and Kvasir-Capsule,
so its declaration names them and the tasks on those datasets and on the datasets that overlap them
are skipped. The paper reports 30 epochs with a cosine schedule, but the checkpoint stopped after
31 epochs of a schedule laid out for 100, before the learning rate had decayed. It starts from the
SVT Kinetics-400 video model, whose spatial weights SVT says come from a self supervised ImageNet-1k
ViT. That ImageNet start leaves no trace in the released weights, at a cosine similarity of 0.00 to
the ImageNet DINO ViT-B/16, where EndoViT and the Endossl ViT-B/16 keep clear traces of theirs. The declaration
keeps ImageNet-1k as claimed. The network is evaluated on single frames, which leaves its temporal
attention, 35.5 M of its 121.3 M parameters, with one frame to attend to.

### EndoVLM

The paper says only ViT-B/16, while the README, the model card and the code describe a DINOv3
ViT-B/16 with four registers. The released code builds that architecture without loading weights,
and the vision encoder shares no structure with the ImageNet MAE, DINO, DeiT III or MoCo v3
ViT-B/16, nor with BiomedCLIP. Whether it started from the public DINOv3 weights, trained on the
web images of LVD-1689M, was not tested, so its initialization is unverified. The paper gives a
batch of 96 examinations and the released script 48. EndoVLM is a preprint, not yet peer reviewed.

### GastroNet

Two versions of GastroNet-5M exist. The ResNet-50 of Boers et al. (2024) trained on 5,014,174
images, and the curated release of Jong et al. (2025), with 4,820,653 images, is the one behind the
DINOv2 model. GastroNet released two DINO ResNet-50, one from random weights and one from the
Billion scale weights of Yalniz et al. (2019), which were fine tuned on ImageNet-1k labels. Our
rows come from the first, whose weights share no structure with the Billion scale ones, as
[costs.md](costs.md#imagenet-exposure) details. The supplement lists SGD with a learning rate of
5e-4 and a weight decay of 0.04, values of the DINO recipe for vision transformers rather than for
the ResNet-50, recorded here as printed. The authors note that the month of training of the study
did not reach full convergence.

## Sources

Each key above names one entry here. Numbers marked as products in [costs.md](costs.md#sources),
such as a global batch, are plain arithmetic on reported numbers. Weight comparisons are cosine
similarities between the flattened weight matrices of the released backbones and of public
ImageNet checkpoints, computed locally from checkpoints already on disk.

- `he2016`: He et al. (2016), [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385),
  CVPR 2016, for the ResNet architecture.
- `dosovitskiy2021`: Dosovitskiy et al. (2021),
  [An Image is Worth 16x16 Words](https://arxiv.org/abs/2010.11929), ICLR 2021, for the vision
  transformer architecture.
- `torchvision2016`: TorchVision maintainers and contributors,
  [TorchVision](https://github.com/pytorch/vision), the weights documentation and the
  [classification references](https://github.com/pytorch/vision/tree/main/references/classification)
  that the V1 weights link to. Their 2017 training script and hardware are unverified.
- `vryniotis2021`: Vryniotis (2021),
  [How to Train State-Of-The-Art Models Using TorchVision's Latest Primitives](https://pytorch.org/blog/how-to-train-state-of-the-art-models-using-torchvision-latest-primitives/),
  with the [recipe comment](https://github.com/pytorch/vision/issues/3995#issuecomment-1013906621)
  and [PR 5201](https://github.com/pytorch/vision/pull/5201) for the V2 weights.
- `touvron2022`: Touvron et al. (2022), [DeiT III: Revenge of the ViT](https://arxiv.org/abs/2204.07118),
  ECCV 2022, and the commands and logs of
  [README_revenge.md](https://github.com/facebookresearch/deit/blob/main/README_revenge.md).
- `caron2021`: Caron et al. (2021),
  [Emerging Properties in Self-Supervised Vision Transformers](https://arxiv.org/abs/2104.14294),
  ICCV 2021, and the `args.txt` and logs of each checkpoint of
  [facebookresearch/dino](https://github.com/facebookresearch/dino).
- `he2022`: He et al. (2022), [Masked Autoencoders Are Scalable Vision Learners](https://arxiv.org/abs/2111.06377),
  CVPR 2022, and the README of [facebookresearch/mae](https://github.com/facebookresearch/mae).
- `chen2021`: Chen et al. (2021),
  [An Empirical Study of Training Self-Supervised Vision Transformers](https://arxiv.org/abs/2104.02057),
  ICCV 2021, and the README, CONFIG.md and `vits.py` of
  [facebookresearch/moco-v3](https://github.com/facebookresearch/moco-v3).
- `oquab2024`: Oquab et al. (2024),
  [DINOv2: Learning Robust Visual Features without Supervision](https://arxiv.org/abs/2304.07193),
  TMLR, and the [model card](https://github.com/facebookresearch/dinov2/blob/main/MODEL_CARD.md).
- `zhang2025`: Zhang et al. (2025), A Multimodal Biomedical Foundation Model Trained from Fifteen
  Million Image-Text Pairs, NEJM AI, [doi:10.1056/AIoa2400640](https://doi.org/10.1056/AIoa2400640),
  the three versions of the [preprint](https://arxiv.org/abs/2303.00915), and the commit history of
  the [Hugging Face repository](https://huggingface.co/microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224).
- `hirsch2023`: Hirsch et al. (2023),
  [Self-supervised Learning for Endoscopic Video Analysis](https://arxiv.org/abs/2308.12394), MICCAI
  2023, its supplementary tables, the [endossl repository](https://github.com/RoyHirsch/endossl), and
  the weight comparison of the released Flax checkpoints.
- `batic2024`: Batić et al. (2024),
  [EndoViT: pretraining vision transformers on a large collection of endoscopic images](https://pmc.ncbi.nlm.nih.gov/articles/PMC11178556/),
  Int J CARS, [doi:10.1007/s11548-024-03091-5](https://doi.org/10.1007/s11548-024-03091-5), the
  [repository](https://github.com/DominikBatic/EndoViT), the
  [model card](https://huggingface.co/egeozsoy/EndoViT), and the arguments stored in the released
  checkpoint.
- `wang2023`: Wang et al. (2023),
  [Foundation Model for Endoscopy Video Analysis via Large-scale Self-supervised Pre-train](https://arxiv.org/abs/2306.16741),
  MICCAI 2023, the [repository](https://github.com/med-air/Endo-FM), the arguments stored in
  `endo_fm.pth`, and Ranasinghe et al. (2022),
  [Self-supervised Video Transformer](https://arxiv.org/abs/2112.01514), CVPR 2022, for the start.
- `yi2026`: Yi et al. (2026),
  [EndoVLM: An Endoscopy Vision-Language Pre-training Model via Anatomy-Guided Sparsity and Progressive Alignment](https://arxiv.org/abs/2608.04472),
  the [repository](https://github.com/Scatteredrain/EndoVLM) and its `main_pretrain.sh`, and the
  [model card](https://huggingface.co/Scatteredrain/EndoVLM).
- `boers2024`: Boers et al. (2024), Foundation models in gastrointestinal endoscopic AI: Impact of
  architecture, pre-training approach and data efficiency, Medical Image Analysis 98,
  [doi:10.1016/j.media.2024.103298](https://doi.org/10.1016/j.media.2024.103298), Sections 3 and 5
  and supplement A and Table 1 for the schedule and hardware.
- `jong2025`: Jong et al. (2025), GastroNet-5M: A Multicenter Dataset for Developing Foundation
  Models in Gastrointestinal Endoscopy, Gastroenterology 170(1),
  [doi:10.1053/j.gastro.2025.07.030](https://doi.org/10.1053/j.gastro.2025.07.030), the
  [dataset card](https://huggingface.co/datasets/BONS-AI-TUE-AMC/GastroNet5M), and the
  [release page](https://cortex.thetavision.nl/dataset-provider/listing/2/), whose terms were not
  re-read.
