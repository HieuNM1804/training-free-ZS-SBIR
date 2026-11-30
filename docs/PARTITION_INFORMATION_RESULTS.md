# Frozen group information: oracle diagnostic

This is explicitly label-assisted diagnosis, not a usable training-free method. All numerical work ran on offline Kaggle. No gradients, model fitting or parameter updates were used.

| Pilot 768; complete galleries | Ext-1 | Ext-2 mAP@200 | TU |
|---|---:|---:|---:|
| Semantic baseline | 74.054 | 74.645 | 72.019 |
| Frozen semantic grouping | 81.366 | 79.907 | 76.257 |
| True class histograms in both groups | 87.013 | 82.115 | 83.326 |
| True query class; gallery group histogram | 97.846 | 98.022 | 92.363 |
| Query group histogram; true gallery class | 89.162 | 80.859 | 90.073 |
| True classes on both sides | 100.000 | 100.000 | 100.000 |

Replacing semantic interpretation by class histograms leaves a substantial gap to perfect retrieval, especially on the query side in Sketchy. Image-weighted majority purity is .855/.806/.854 for sketch groups and .963/.954/.922 for photo groups. The grouping control has both interpretation errors and class mixing; making its text representation more elaborate cannot by itself establish a solution to the mixing problem.

These comparisons are not upper bounds: histogram dot products and native semantic tie breaking are fixed readouts. Oracle labels make the controls undeployable. The gallery-only oracle can underperform the two-histogram oracle on Ext-2 because this metric and the residual ordering differ. The high mapped-group AUROC from the preceding taxonomy test must therefore not be mistaken for sufficient image-level retrieval accuracy.

Baseline and frozen grouping replay exactly. Independent AP checks differ by at most 2.981e-7. Every group histogram was checked against direct counts; row sums pass. True-class retrieval is perfect as required. Per-query tensors, histograms, logs and class-bootstrap summaries are preserved.

[Protocol](PARTITION_INFORMATION_PROTOCOL.md) · [verification](results/partition-information/remote-snapshot/verification.json). Archive SHA-256: `71694b913eed6577531f467d3a898ca8466e44d31ceed8a2ef612d809a8e6ce9`.