# Pretraining on REAL-Colon: results so far

Results of issue 8 as of 2026-12-06: the ViT-B/14 of DINOv2 continued with self supervised
methods on the REAL-Colon training videos, a control continued on natural images, and their
evaluation on every task of the benchmark. **These results are preliminary.** Each method was
pretrained once (one seed, except MoCo v3 with two), the recipes are the untuned starting points
of [pretraining.md](pretraining.md), and the runs from random weights and the second seeds of DINO
and MAE are still running. The rows of the twelve models below are on the leaderboard.

## What was trained

| Model | Start | Method | Corpus | Epochs | Batch | Final loss | Time | Hardware |
|---|---|---|---|---|---|---|---|---|
| `realcolon-vitb14-dino` | DINOv2 | DINO | REAL-Colon | 20 | 128 | 7.53 | 2.1 h | H100 |
| `realcolon-vitb14-moco` | DINOv2 | MoCo v3 | REAL-Colon | 20 | 256 | 1.96 | 1.1 h | H100 |
| `realcolon-vitb14-mae` | DINOv2 | MAE | REAL-Colon | 50 | 256 | 0.119 | 1.4 h | H100 |
| `realcolon-vitb14-moco-seed1` | DINOv2 | MoCo v3, second seed | REAL-Colon | 20 | 256 | 2.04 | 7.3 h | GB10 |
| `natural-vitb14-dino` | DINOv2 | DINO, control | natural images | 20 | 128 | 6.39 | 1.1 h | H100 |
| `natural-vitb14-moco` | DINOv2 | MoCo v3, control | natural images | 20 | 256 | 1.39 | 0.7 h | H100 |

- **Corpus:** `real-colon-train`, the 48 training and validation videos at one frame per second,
  79k frames. Before every run, each unit's frame count was checked against the card
  (`ceil(frames / stride)`). The 12 official test videos are never read.
- **Overlap check:** `polyps-data check` on the cached frames found no copy and no near
  duplicate of any test image. It flagged 113 look-alike candidates, mostly dark or blurred
  frames, and all of them failed the thumbnail correlation that confirms a duplicate.
- **Control:** `natural-control`, the Places365 validation images and Imagenette, about 50k
  generic photographs. The controls follow the same recipe and the same steps per epoch as the
  REAL-Colon runs (612 for DINO, 300 for MoCo v3), so they differ only in the images.
- **DINO at batch 128:** batch 256 runs out of memory on an 80 GB H100. The learning rate is
  scaled as the recipe prescribes.
- **Evaluation:** every task at 224 pixels and the dense tasks at 448, with the default
  protocols, label budgets, 5 seeds and 1000 bootstrap resamples. In all, 36 evaluation units of
  one encoder and one task family each.

## How to read the tables

A cell is the mean difference of the primary score against the reference, then, in brackets,
the settings where the model is ahead out of those compared, and the clear wins and clear
losses. A difference is clear when the 95% bootstrap intervals of the two models do not
overlap, a conservative reading. "Full budget, main protocol" means the full label budget with
the linear probe (`linear`, `linear_seg` or `linear_det`). Every number follows from the rows of
`results/leaderboard.csv`. Paired tests with Holm's correction, through `Contrast` entries in
`evaluation/images.py`, will replace the comparison of intervals once the per image records of
these models are shared.

## 1. Against the starting encoder

Each model against `dinov2-vitb14`, or `dinov2-vitb14-448` at 448 pixels. Full budget, main
protocol.

| Model | Input | Classification | Ordinal | Segmentation | Detection |
|---|---|---|---|---|---|
| `realcolon-dino` | 224 | +0.004 (4/11; +1/−1) | +0.052 (5/5; +1/−0) | +0.029 (7/9; +0/−0) | +0.061 (9/10; +1/−0) |
| `realcolon-dino` | 448 | — | — | -0.015 (3/9; +0/−0) | +0.019 (8/10; +0/−0) |
| `realcolon-moco` | 224 | -0.007 (4/11; +1/−1) | +0.038 (4/5; +1/−1) | -0.009 (2/9; +0/−0) | +0.064 (8/10; +2/−0) |
| `realcolon-moco` | 448 | — | — | -0.039 (2/9; +0/−0) | +0.009 (6/10; +1/−0) |
| `realcolon-moco-seed1` | 224 | -0.005 (4/11; +0/−1) | +0.044 (4/5; +0/−0) | -0.007 (3/9; +0/−0) | +0.047 (8/10; +1/−0) |
| `realcolon-moco-seed1` | 448 | — | — | -0.031 (2/9; +0/−0) | +0.009 (5/10; +1/−0) |
| `realcolon-mae` | 224 | -0.061 (3/11; +0/−6) | -0.053 (2/5; +0/−3) | -0.246 (0/9; +0/−6) | -0.062 (2/10; +1/−2) |
| `realcolon-mae` | 448 | — | — | -0.346 (0/9; +0/−8) | -0.095 (1/10; +1/−4) |
| `natural-dino` | 224 | -0.011 (3/11; +0/−1) | +0.004 (2/5; +1/−0) | +0.015 (5/9; +0/−0) | -0.012 (4/10; +0/−0) |
| `natural-dino` | 448 | — | — | -0.047 (1/9; +0/−1) | -0.049 (3/10; +0/−1) |
| `natural-moco` | 224 | -0.013 (3/11; +0/−2) | +0.017 (4/5; +0/−0) | -0.004 (4/9; +0/−0) | +0.000 (6/10; +1/−0) |
| `natural-moco` | 448 | — | — | -0.031 (1/9; +0/−0) | -0.030 (1/10; +0/−0) |

- **DINO and MoCo v3 continued on REAL-Colon** gain on detection (+0.06), ordinal grading
  (+0.04 to +0.05) and, for DINO, segmentation at 224 pixels (+0.03). Linear classification
  with all labels is unchanged.
- **MAE continued from DINOv2 hurts frozen features everywhere,** worst on segmentation (−0.25
  at 224, −0.35 at 448). MAE representations are known to need fine tuning, and continuing
  DINOv2 with a reconstruction objective undoes what it had for frozen probes.
- **The natural image controls** stay close to DINOv2 at 224 pixels and lose a little at 448.

## 2. Where continued pretraining loses: the geometry of the features

Classification only, by protocol (all budgets of a protocol pooled except for the linear probe).

| Model | Linear, full | Linear, reduced | kNN | Retrieval | k-means |
|---|---|---|---|---|---|
| `realcolon-dino` | +0.004 (4/11; +1/−1) | -0.049 (14/55; +7/−30) | -0.068 (18/66; +1/−43) | -0.043 (17/66; +8/−44) | -0.158 (3/11; +2/−7) |
| `realcolon-moco` | -0.007 (4/11; +1/−1) | -0.043 (15/55; +6/−31) | -0.051 (18/66; +6/−38) | -0.022 (23/66; +14/−35) | -0.096 (4/11; +2/−7) |
| `realcolon-moco-seed1` | -0.005 (4/11; +0/−1) | -0.042 (18/55; +7/−30) | -0.052 (20/66; +8/−38) | -0.021 (23/66; +15/−34) | -0.093 (3/11; +2/−7) |
| `realcolon-mae` | -0.061 (3/11; +0/−6) | -0.070 (9/55; +5/−41) | -0.089 (6/66; +2/−55) | -0.021 (12/66; +9/−38) | -0.094 (2/11; +1/−7) |
| `natural-dino` | -0.011 (3/11; +0/−1) | -0.023 (10/55; +3/−23) | -0.028 (7/66; +0/−26) | -0.012 (15/66; +3/−30) | -0.066 (2/11; +1/−7) |
| `natural-moco` | -0.013 (3/11; +0/−2) | -0.046 (7/55; +3/−33) | -0.062 (3/66; +0/−49) | -0.028 (14/66; +4/−38) | -0.091 (3/11; +1/−7) |

All continued models, the natural controls included, lose on kNN, retrieval and k-means and with
few labels. These protocols read the geometry of the embedding space rather than its linear
separability. Training on further, narrower data reorganises that geometry, whatever the data.
The losses are smaller for the natural control DINO than for the REAL-Colon DINO, and larger for
the natural control MoCo v3 than for the REAL-Colon MoCo v3.

## 3. Domain effect: REAL-Colon against the natural image control

The same recipe and number of steps, only the images differ. Full budget, main protocol:

| Method | Input | Classification | Ordinal | Segmentation | Detection |
|---|---|---|---|---|---|
| DINO | 224 | +0.015 (9/11; +0/−0) | +0.048 (4/5; +1/−0) | +0.014 (6/9; +1/−0) | +0.073 (10/10; +3/−0) |
| DINO | 448 | — | — | +0.031 (8/9; +1/−0) | +0.068 (9/10; +4/−0) |
| MoCo v3 | 224 | +0.006 (7/11; +1/−0) | +0.021 (4/5; +0/−1) | -0.005 (4/9; +0/−0) | +0.064 (8/10; +1/−0) |
| MoCo v3 | 448 | — | — | -0.008 (3/9; +0/−0) | +0.039 (9/10; +1/−0) |

All protocols and budgets pooled, 224 and 448 pixels:

| Method | Classification | Ordinal | Segmentation | Detection |
|---|---|---|---|---|
| DINO | -0.033 (75/209; +31/−106) | +0.033 (65/95; +41/−18) | +0.025 (50/60; +9/−0) | +0.043 (56/68; +24/−0) |
| MoCo v3 | +0.006 (125/209; +63/−48) | +0.058 (75/95; +46/−7) | +0.006 (38/60; +1/−0) | +0.029 (55/68; +14/−0) |

The endoscopy data, not the extra training, drives the gains on the dense and ordinal tasks.
With DINO, REAL-Colon is ahead of its control in every family under the main protocol, with 10
clear wins and no clear loss. The largest effect is on detection: +0.07 at both sizes. Pooling
every protocol, DINO on REAL-Colon still loses on classification against its control (−0.033).
It keeps the linear separability but loses more of the global structure, which is the cost of
specialising.

## 4. Task by task

Difference against `dinov2-vitb14` at 224 pixels, full budget, main protocol, with the domain
effect of DINO in the last column. Tasks are grouped by the imaging modality of their dataset.

| Task | Modality | DINO | MoCo v3 | MAE | DINO − control |
|---|---|---|---|---|---|
| `det/polypdb-bli-boxes` | WLI, NBI, LCI, BLI and FICE stills | +0.088 | -0.050 | -0.083 | +0.114 |
| `det/polypdb-fice-boxes` | WLI, NBI, LCI, BLI and FICE stills | -0.004 | +0.038 | -0.170 | +0.075 |
| `det/polypdb-lci-boxes` | WLI, NBI, LCI, BLI and FICE stills | +0.181 | +0.516 | +0.004 | +0.079 |
| `det/polypdb-nbi-boxes` | WLI, NBI, LCI, BLI and FICE stills | +0.009 | +0.031 | -0.127 | +0.035 |
| `det/polypdb-wli-boxes` | WLI, NBI, LCI, BLI and FICE stills | +0.096 | +0.017 | -0.210 | +0.120 |
| `seg/polypdb-bli` | WLI, NBI, LCI, BLI and FICE stills | +0.010 | -0.052 | -0.364 | -0.019 |
| `seg/polypdb-fice` | WLI, NBI, LCI, BLI and FICE stills | +0.134 | -0.034 | -0.310 | +0.043 |
| `seg/polypdb-lci` | WLI, NBI, LCI, BLI and FICE stills | +0.056 | +0.027 | -0.408 | -0.027 |
| `seg/polypdb-nbi` | WLI, NBI, LCI, BLI and FICE stills | -0.015 | -0.022 | -0.255 | +0.004 |
| `seg/polypdb-wli` | WLI, NBI, LCI, BLI and FICE stills | +0.040 | -0.002 | -0.359 | +0.080 |
| `cls/gastrovision` | colonoscopy and gastroscopy stills | -0.016 | -0.015 | -0.117 | +0.009 |
| `cls/hyperkvasir` | colonoscopy and gastroscopy stills | -0.014 | -0.018 | -0.058 | +0.002 |
| `cls/hyperkvasir-bbps` | colonoscopy and gastroscopy stills | +0.005 | +0.004 | +0.003 | +0.005 |
| `cls/hyperkvasir-esophagitis` | colonoscopy and gastroscopy stills | -0.019 | -0.009 | -0.098 | -0.001 |
| `cls/hyperkvasir-landmarks` | colonoscopy and gastroscopy stills | -0.000 | -0.006 | -0.004 | -0.002 |
| `cls/kvasir-v2` | colonoscopy and gastroscopy stills | -0.002 | -0.001 | -0.061 | +0.007 |
| `det/kvasir-instrument-boxes` | colonoscopy and gastroscopy stills | +0.129 | +0.042 | +0.216 | +0.195 |
| `ordinal/hyperkvasir-uc` | colonoscopy and gastroscopy stills | +0.073 | +0.061 | -0.156 | +0.102 |
| `seg/kvasir-instrument` | colonoscopy and gastroscopy stills | +0.019 | -0.003 | -0.037 | +0.007 |
| `ordinal/nerthus` | colonoscopy video frames | +0.083 | -0.077 | -0.160 | -0.006 |
| `det/ead2020-boxes` | endoscopy video frames from several centres and imaging modalities | +0.010 | +0.008 | -0.011 | +0.003 |
| `seg/ead2020-masks` | endoscopy video frames from several centres and imaging modalities | +0.011 | +0.017 | -0.104 | +0.020 |
| `cls/kvasir-capsule` | small bowel capsule video frames | -0.034 | -0.057 | -0.018 | +0.007 |
| `det/kvasir-capsule-boxes` | small bowel capsule video frames | +0.016 | +0.040 | -0.006 | +0.015 |
| `cls/cad-sel` | white light colonoscopy and endoscopic ultrasound stills | +0.107 | +0.051 | -0.288 | +0.115 |
| `cls/limuc-remission` | white light colonoscopy stills | +0.004 | +0.004 | -0.043 | +0.011 |
| `det/kvasir-seg-boxes` | white light colonoscopy stills | +0.076 | +0.026 | -0.188 | +0.091 |
| `ordinal/limuc-mayo` | white light colonoscopy stills | +0.014 | +0.041 | -0.118 | +0.049 |
| `seg/kvasir-seg` | white light colonoscopy stills | +0.021 | -0.009 | -0.283 | +0.041 |
| `cls/gastrohun` | white light gastroscopy stills | +0.010 | -0.034 | +0.018 | +0.006 |
| `cls/wcebleedgen` | wireless capsule endoscopy frames | -0.000 | +0.001 | +0.000 | +0.002 |
| `det/wcebleedgen-boxes` | wireless capsule endoscopy frames | +0.011 | -0.025 | -0.041 | +0.006 |
| `ordinal/ai-koda-ov` | wireless capsule endoscopy frames | +0.013 | +0.073 | +0.079 | +0.054 |
| `ordinal/ai-koda-vm` | wireless capsule endoscopy frames | +0.078 | +0.090 | +0.093 | +0.041 |
| `seg/wcebleedgen-mask` | wireless capsule endoscopy frames | -0.011 | -0.007 | -0.094 | -0.020 |

The gains concentrate on colonoscopy:

- PolypDB detection, for instance LCI +0.18 and WLI +0.10;
- Kvasir-SEG boxes +0.08;
- CAD-SEL +0.11, Nerthus +0.08 and HyperKvasir UC +0.07;
- Kvasir-Instrument boxes +0.13.

Classification of upper GI and capsule findings loses slightly: GastroVision −0.02, HyperKvasir
oesophagitis −0.02 and Kvasir-Capsule −0.03.

## 5. Seed to seed

Two pretraining seeds of MoCo v3 continued on REAL-Colon, the second trained on a GB10 instead
of an H100. Full budget, main protocol.

| Family | MoCo seed 0 | MoCo seed 1 |
|---|---|---|
| Classification | -0.007 (4/11; +1/−1) | -0.005 (4/11; +0/−1) |
| Ordinal | +0.038 (4/5; +1/−1) | +0.044 (4/5; +0/−0) |
| Segmentation | -0.009 (2/9; +0/−0) | -0.007 (3/9; +0/−0) |
| Detection | +0.064 (8/10; +2/−0) | +0.047 (8/10; +1/−0) |

The second seed reproduces the pattern of the first within about 0.02 in every family.

## 6. Among all models

Score scaled between the untrained ResNet-50 (0) and the best model of each setting (1),
averaged per family, with the rank among all current models in brackets. Full budget, main
protocol.

| Model | cls@224 | ordinal@224 | seg@224 | det@224 | seg@448 | det@448 |
|---|---|---|---|---|---|---|
| `realcolon-dino` | 0.79 (13/34) | 0.71 (7/34) | 0.88 (5/37) | 0.62 (4/37) |  |  |
| `realcolon-dino-448` |  |  |  |  | 0.88 (4/33) | 0.65 (3/33) |
| `realcolon-moco` | 0.72 (18/34) | 0.71 (5/34) | 0.81 (11/37) | 0.61 (7/37) |  |  |
| `realcolon-moco-448` |  |  |  |  | 0.84 (9/33) | 0.60 (6/33) |
| `realcolon-mae` | 0.53 (31/34) | 0.49 (13/34) | 0.37 (34/37) | 0.17 (33/37) |  |  |
| `realcolon-mae-448` |  |  |  |  | 0.31 (31/33) | 0.24 (30/33) |
| `natural-dino` | 0.68 (25/34) | 0.34 (14/34) | 0.85 (6/37) | 0.39 (21/37) |  |  |
| `natural-dino-448` |  |  |  |  | 0.84 (8/33) | 0.45 (17/33) |
| `dinov2-vitb14` | 0.76 (16/34) | 0.06 (27/34) | 0.83 (10/37) | 0.41 (19/37) |  |  |
| `dinov2-vitb14-448` |  |  |  |  | 0.91 (3/33) | 0.56 (8/33) |
| `dinov2-vitl14` | 0.84 (4/34) | 0.30 (16/34) | 0.85 (7/37) | 0.51 (10/37) |  |  |
| `gastronet-resnet50` | 0.98 (1/34) | 0.95 (1/34) | 0.90 (3/37) | 0.75 (2/37) |  |  |
| `gastronet-resnet50-448` |  |  |  |  | 0.83 (10/33) | 0.54 (9/33) |
| `endossl-colon-vitb16` | 0.82 (9/34) | 0.71 (6/34) | 0.79 (16/37) | 0.59 (8/37) |  |  |
| `imagenet-dino-vitb16` | 0.87 (2/34) | 0.69 (8/34) | 0.80 (14/37) | 0.49 (12/37) |  |  |

The continued DINO moves from rank 27 to rank 7 on ordinal grading, and from 19 to 4 on
detection at 224 pixels. It does not reach GastroNet ResNet-50, pretrained on about 5 million
endoscopy images, which stays first on classification and grading.

## Other findings of this sprint

- **Issue 57, the patch grid:** the grid does not explain the lead of DINOv2 on dense tasks.
  With the same 28 by 28 or 32 by 32 grid, DINOv2 still leads DINO ViT-B/16 by about 0.09, and
  a finer grid does not help the ViT-B/16 references.
- **Issue 11, AI-KODA:** the cleanliness grades are mostly a colour statistic. A logistic
  regression on 19 plain image statistics reaches a quadratic kappa of 0.831 on OV, against
  0.836 for the best encoder, and 0.739 on VM. The analysis is in the comment on #11.
- **Corpus card fix:** REAL-Colon unit 001-012 names its frames with a trailing `.0`, which the
  frame pattern of the card did not match, so it was cached with no frame. The fix comes in its
  own pull request. Every run reported here trained on all 48 videos, since the frame count of
  each unit was checked against the card before training.

## Still running

| Run | Where | Expected |
|---|---|---|
| DINO from random weights, 100 epochs | DGX H100 | about 13 h of training, then evaluation |
| MoCo v3 from random weights, 100 epochs | laudite GB10 | about 33 h of training, then evaluation |
| MAE from random weights, 400 epochs | DGX queue | not started |
| DINO and MAE, second seed | DGX queue | not started |

## How the rows were obtained

Every model was evaluated in units of one encoder and one task family, each with its own copy of
the leaderboard and `--resume`, on DGX H100 nodes and on the DGX Spark nodes of laudite. The rows
were merged into `results/leaderboard.csv` with `Leaderboard.upsert`. The task and protocol hashes
of every merged row match those of the current rows, so no other model's row changed.
