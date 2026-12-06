# Task and metric ratings

Core subset, 23 of 35 tasks: `cls/cad-sel`, `cls/gastrohun`, `cls/gastrovision`, `cls/hyperkvasir`, `cls/hyperkvasir-esophagitis`, `cls/hyperkvasir-landmarks`, `cls/kvasir-capsule`, `cls/kvasir-v2`, `cls/limuc-remission`, `det/ead2020-boxes`, `det/kvasir-capsule-boxes`, `det/kvasir-instrument-boxes`, `det/kvasir-seg-boxes`, `det/polypdb-wli-boxes`, `det/wcebleedgen-boxes`, `ordinal/hyperkvasir-uc`, `ordinal/limuc-mayo`, `ordinal/nerthus`, `seg/ead2020-masks`, `seg/kvasir-instrument`, `seg/kvasir-seg`, `seg/polypdb-wli`, `seg/wcebleedgen-mask`.

## Main protocols

| Flag | Settings |
|---|---|
| resolved | 30 |
| equivalent | 1 |
| underpowered | 4 |
| inconclusive | 0 |
| small | 8 |
| saturated | 0 |
| ceiling bound | 1 |
| floor level | 3 |
| pool sensitive | 5 |

## Primary metrics

Dominance and the secondary metric need a pool of 5 pretrained encoders in some setting of the family, and read n/a until then.

| Family | Metric | Power | Swaps | Reliability | Dominated by | Secondary |
|---|---|---|---|---|---|---|
| classification | mcc | 0.42 | 0.073 | nan | accuracy cohen_kappa weighted_f1 | brier |
| classification binary | auroc | 0.11 | 0.122 | nan | auprc | brier |
| clustering | ami | 0.54 | 0.063 | 1.00 | none | ari |
| detection | box_ap50 | 0.26 | 0.112 | 0.97 | none | box_ar100 |
| multilabel_segmentation | dice | 0.46 | 0.063 | 0.99 | f2 iou nsd nsd_strict | recall |
| ordinal | quadratic_kappa | 0.36 | 0.088 | nan | none | brier |
| retrieval | map_at_r | 0.81 | 0.023 | nan | map | precision_at_5 |
| segmentation | dice | 0.33 | 0.087 | 1.00 | iou | weighted_f_measure |
