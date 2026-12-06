# Pretraining gains and image analyses

## Gains at the full budget

Gain of the second encoder over the range of the primary metric, median over the settings of the main protocols, with the share of settings where Holm's correction finds the second encoder better or worse.

| contrast | isolates | settings | median gain | better | worse |
|---|---|---|---|---|---|
| rn50 labels | ImageNet labels | 35 | 0.112 | 0.714 | 0.029 |
| rn50 dino | ImageNet, no labels | 35 | 0.137 | 0.771 | 0.029 |
| rn50 labels vs dino | labels over DINO | 35 | -0.010 | 0.000 | 0.229 |
| rn50 endoscopy dino | endoscopy over ImageNet, DINO | 35 | 0.039 | 0.457 | 0.000 |
| rn50 endoscopy vs labels | endoscopy DINO over ImageNet labels | 35 | 0.055 | 0.600 | 0.000 |
| vitb labels | ImageNet labels | 35 | 0.122 | 0.771 | 0.029 |
| vitb dino | ImageNet, DINO | 35 | 0.135 | 0.771 | 0.000 |
| vitb mae | ImageNet, MAE | 35 | 0.126 | 0.714 | 0.000 |
| vitb mocov3 | ImageNet, MoCo v3 | 35 | 0.140 | 0.771 | 0.000 |
| vitb biomedclip | biomedical image text | 35 | 0.137 | 0.743 | 0.000 |
| vitb mae to endovit | endoscopy MAE continuing ImageNet MAE | 35 | -0.009 | 0.086 | 0.114 |
| vitb dino to endossl | colonoscopy MSN continuing ImageNet DINO | 35 | 0.001 | 0.029 | 0.086 |
| architecture untrained | ViT-B/16 over ResNet-50 | 35 | 0.002 | 0.143 | 0.229 |
| architecture labels | ViT-B/16 over ResNet-50, ImageNet labels | 35 | 0.013 | 0.229 | 0.029 |

Median gain by family.

| contrast | classification | classification binary | detection | ordinal | multilabel_segmentation | segmentation |
|---|---|---|---|---|---|---|
| rn50 labels | 0.056 | 0.052 | 0.153 | 0.015 | 0.176 | 0.402 |
| rn50 dino | 0.079 | 0.051 | 0.140 | 0.137 | 0.176 | 0.441 |
| rn50 labels vs dino | -0.017 | 0.000 | -0.002 | -0.042 | 0.000 | -0.010 |
| rn50 endoscopy dino | 0.022 | 0.007 | 0.164 | 0.039 | 0.024 | 0.084 |
| rn50 endoscopy vs labels | 0.032 | 0.013 | 0.096 | 0.055 | 0.024 | 0.091 |
| vitb labels | 0.075 | 0.061 | 0.193 | 0.076 | 0.144 | 0.451 |
| vitb dino | 0.080 | 0.079 | 0.187 | 0.121 | 0.156 | 0.464 |
| vitb mae | 0.059 | 0.054 | 0.218 | 0.100 | 0.158 | 0.470 |
| vitb mocov3 | 0.077 | 0.075 | 0.154 | 0.098 | 0.176 | 0.469 |
| vitb biomedclip | 0.075 | 0.080 | 0.149 | 0.002 | 0.158 | 0.399 |
| vitb mae to endovit | -0.005 | -0.001 | -0.050 | 0.006 | -0.016 | -0.045 |
| vitb dino to endossl | -0.005 | 0.001 | 0.018 | 0.003 | 0.021 | 0.009 |
| architecture untrained | 0.007 | 0.003 | -0.025 | 0.016 | 0.046 | -0.045 |
| architecture labels | 0.012 | 0.002 | -0.033 | 0.028 | 0.013 | 0.020 |

## Gains over label budgets

Median gain over tasks at every budget of the 224 pixel encoders.

| contrast | full | frac:0.1 | frac:0.01 | n:100 | n:50 | n:10 | shots:10 | shots:5 | shots:1 |
|---|---|---|---|---|---|---|---|---|---|
| rn50 labels | 0.117 | 0.065 | 0.040 | 0.134 | 0.108 | 0.046 | 0.087 | 0.060 | -0.002 |
| rn50 dino | 0.131 | 0.086 | 0.085 | 0.140 | 0.100 | 0.066 | 0.132 | 0.111 | 0.017 |
| rn50 labels vs dino | -0.012 | -0.018 | -0.036 | -0.006 | -0.012 | -0.017 | -0.053 | -0.056 | -0.035 |
| rn50 endoscopy dino | 0.040 | 0.047 | 0.068 | 0.097 | 0.097 | 0.065 | 0.058 | 0.076 | 0.052 |
| rn50 endoscopy vs labels | 0.057 | 0.076 | 0.121 | 0.113 | 0.089 | 0.074 | 0.111 | 0.128 | 0.105 |
| vitb labels | 0.112 | 0.075 | 0.075 | 0.122 | 0.100 | 0.056 | 0.102 | 0.097 | 0.028 |
| vitb dino | 0.145 | 0.103 | 0.103 | 0.217 | 0.126 | 0.096 | 0.125 | 0.117 | 0.062 |
| vitb mae | 0.126 | 0.072 | 0.071 | 0.205 | 0.150 | 0.087 | 0.087 | 0.071 | 0.035 |
| vitb mocov3 | 0.138 | 0.094 | 0.094 | 0.182 | 0.125 | 0.065 | 0.115 | 0.101 | 0.036 |
| vitb biomedclip | 0.126 | 0.085 | 0.121 | 0.132 | 0.090 | 0.058 | 0.110 | 0.116 | 0.059 |
| vitb mae to endovit | -0.009 | -0.003 | -0.023 | -0.012 | -0.003 | -0.011 | -0.008 | -0.014 | -0.014 |
| vitb dino to endossl | 0.000 | 0.005 | 0.017 | 0.008 | 0.004 | 0.006 | 0.008 | 0.006 | 0.009 |
| architecture untrained | 0.001 | 0.033 | 0.027 | -0.028 | -0.021 | -0.007 | 0.022 | 0.032 | 0.001 |
| architecture labels | 0.012 | 0.021 | 0.035 | 0.006 | 0.012 | 0.004 | 0.031 | 0.063 | 0.029 |

## Error consistency

Median over settings of the kappa of the two encoders, or the correlation of their per image values for segmentation, next to the median over pairs of pretrained encoders of the same settings.

| contrast | measure | value | typical |
|---|---|---|---|
| rn50 labels | kappa | 0.261 | 0.417 |
| rn50 dino | kappa | 0.243 | 0.417 |
| rn50 labels vs dino | kappa | 0.574 | 0.417 |
| rn50 endoscopy dino | kappa | 0.490 | 0.417 |
| rn50 endoscopy vs labels | kappa | 0.414 | 0.417 |
| vitb labels | kappa | 0.248 | 0.417 |
| vitb dino | kappa | 0.236 | 0.417 |
| vitb mae | kappa | 0.377 | 0.417 |
| vitb mocov3 | kappa | 0.243 | 0.417 |
| vitb biomedclip | kappa | 0.292 | 0.417 |
| vitb mae to endovit | kappa | 0.488 | 0.417 |
| vitb dino to endossl | kappa | 0.565 | 0.417 |
| architecture untrained | kappa | 0.343 | 0.417 |
| architecture labels | kappa | 0.488 | 0.417 |
| rn50 labels | correlation | 0.398 | 0.765 |
| rn50 dino | correlation | 0.460 | 0.765 |
| rn50 labels vs dino | correlation | 0.860 | 0.765 |
| rn50 endoscopy dino | correlation | 0.708 | 0.765 |
| rn50 endoscopy vs labels | correlation | 0.797 | 0.765 |
| vitb labels | correlation | 0.351 | 0.765 |
| vitb dino | correlation | 0.350 | 0.765 |
| vitb mae | correlation | 0.347 | 0.765 |
| vitb mocov3 | correlation | 0.300 | 0.765 |
| vitb biomedclip | correlation | 0.411 | 0.765 |
| vitb mae to endovit | correlation | 0.773 | 0.765 |
| vitb dino to endossl | correlation | 0.802 | 0.765 |
| architecture untrained | correlation | 0.127 | 0.765 |
| architecture labels | correlation | 0.802 | 0.765 |

## Images

Shares of the test images of each setting of the main protocols.

| task | protocol | missed_by_all | solved_by_all | pretraining_only | pretrained_disagree |
|---|---|---|---|---|---|
| cls/cad-sel | linear | 0.104 | 0.285 | 0.074 | 0.561 |
| cls/gastrohun | linear | 0.020 | 0.112 | 0.100 | 0.808 |
| cls/gastrovision | linear | 0.035 | 0.238 | 0.103 | 0.599 |
| cls/hyperkvasir | linear | 0.025 | 0.503 | 0.038 | 0.354 |
| cls/hyperkvasir-bbps | linear | 0.003 | 0.865 | 0.000 | 0.098 |
| cls/hyperkvasir-esophagitis | linear | 0.027 | 0.286 | 0.081 | 0.623 |
| cls/hyperkvasir-landmarks | linear | 0.000 | 0.854 | 0.007 | 0.063 |
| cls/kvasir-capsule | linear | 0.125 | 0.453 | 0.013 | 0.365 |
| cls/kvasir-v2 | linear | 0.004 | 0.441 | 0.055 | 0.404 |
| cls/limuc-remission | linear | 0.004 | 0.668 | 0.056 | 0.235 |
| cls/wcebleedgen | linear | 0.000 | 0.794 | 0.000 | 0.139 |
| ordinal/ai-koda-ov | linear | 0.028 | 0.042 | 0.047 | 0.913 |
| ordinal/ai-koda-vm | linear | 0.038 | 0.282 | 0.017 | 0.640 |
| ordinal/hyperkvasir-uc | linear | 0.065 | 0.035 | 0.065 | 0.860 |
| ordinal/limuc-mayo | linear | 0.017 | 0.263 | 0.071 | 0.643 |
| ordinal/nerthus | linear | 0.007 | 0.294 | 0.018 | 0.637 |
| seg/ead2020-masks | linear_seg | 0.706 | 0.000 | 0.067 | 0.286 |
| seg/kvasir-instrument | linear_seg | 0.000 | 0.186 | 0.059 | 0.085 |
| seg/kvasir-seg | linear_seg | 0.015 | 0.010 | 0.535 | 0.330 |
| seg/polypdb-bli | linear_seg | 0.000 | 0.000 | 0.571 | 1.000 |
| seg/polypdb-fice | linear_seg | 0.000 | 0.000 | 0.429 | 0.571 |
| seg/polypdb-lci | linear_seg | 0.000 | 0.000 | 0.833 | 0.667 |
| seg/polypdb-nbi | linear_seg | 0.071 | 0.000 | 0.714 | 0.571 |
| seg/polypdb-wli | linear_seg | 0.011 | 0.003 | 0.718 | 0.587 |
| seg/wcebleedgen-mask | linear_seg | 0.130 | 0.351 | 0.153 | 0.500 |
