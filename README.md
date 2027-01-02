# Training-free zero-shot sketch-based image retrieval

Frozen OpenAI CLIP ViT-B/32 scores each sketch–photo pair independently. Training, gallery statistics and query expansion are excluded from the [current study](patch-research/GOAL.md).

| Sketchy | Ext-1 mAP@all | Ext-2 mAP@200 |
|---|---:|---:|
| FP | 69.16 | 64.69 |
| P376 | 76.44 | 75.32 |
| P376 with four sketch views | 78.62 | 78.90 |

Both splits are development sets. The target of a new method gaining five points on both splits remains open.

[Experiments](patch-research/README.md) · [Code and results](patch-research/patchstudy/) · [Previous setup and benchmarks](https://github.com/HieuNM1804/training-free-ZS-SBIR/blob/f42b7d6f/README.md) · [Literature review](docs/TRAINING_FREE_LITERATURE_VI.md)
