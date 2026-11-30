# Entropy selection versus crop area: no distinct advantage established

This post-hypothesis ablation reuses the frozen ZERO view embeddings. It is not a proposed method. All numerical work ran on offline Kaggle without gradients, training or new image encoding.

| Mean of19 view probabilities,256 pilot queries | Ext1 | Ext2 | TU |
|---|---:|---:|---:|
| Lowest entropy | 74.714 | 74.590 | 74.453 |
| Largest crop area | 75.165 | 74.010 | 74.258 |
| Fixed random subset | 73.765 | 73.341 | 72.486 |

Largest-area minus entropy deltas are +0.451/-0.581/-0.195 mAP points, with paired class-bootstrap95% intervals [-1.003,1.787], [-2.371,0.860] and [-1.531,1.007]. None establishes a difference. These findings do not prove equivalence, nor that crop area fully explains entropy selection. Random selection is lower on all three splits, with its interval excluding zero only on TU.

Entropy-selected AP and the original baseline replay exactly. Subsets contain19 unique valid indices; area ordering and seeded random selection are verified. Gallery and query identities match the previous run, and independent ranking checks pass. No view-count, temperature or crop sweep follows. This closes the ZERO transfer investigation without a novelty claim or a full-query improvement claim.

[Protocol](ZERO_CROP_PROTOCOL.md) · [Verification](results/zero-crop/remote-snapshot/verification.json). Archive SHA-256: `531892370f50f31a919dc4b62d082e44fa36915cc3991ea90229b4036a585731`. The archive preserves source, subset indices, per-query AP, reports and comparisons. The main research objective remains unmet.
