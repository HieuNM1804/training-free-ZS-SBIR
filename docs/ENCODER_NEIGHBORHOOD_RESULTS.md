# Local neighborhood evidence in the independent encoder

Diagnostic only. All numerical work ran on offline Kaggle with frozen cached features, no training or gradients. This complements the preceding marginal AUROC test; it does not produce full-gallery mAP.

| Photo-to-photo class-macro purity at 16 neighbors; fixed 2,048-photo subset | Ext-1 | Ext-2 | TU |
|---|---:|---:|---:|
| DINOv2 | .9607 | .9442 | .8361 |
| CLIP visual | .9244 | .9076 | .8183 |
| CLIP semantic | .9030 | .9122 | .8608 |

DINO has stronger local photo neighborhoods than CLIP visual, while its cross-domain sketch-to-photo retrieval remains poor. At one photo neighbor, DINO gives .9784/.9695/.9091 compared with .9643/.9505/.9074 for CLIP visual. At 64 neighbors DINO gives .8897/.8388/.6603 versus .7856/.7520/.6092. These subset values support a fixed retrieval-space control but do not establish a new cross-domain principle. On TU, semantic neighborhoods outperform DINO at 16 and 64 neighbors. All rank budgets and all directions are retained; none is selected per benchmark.

The candidate subsets and original-view features are identical across encoders. Within-domain rankings exclude self. Top-k relevance counts were independently enumerated on sample anchors. A separate set of 128 positive-negative pairs per anchor measures conditional errors; those oracle statistics do not supply a deployable error detector. Per-anchor values, class means, bootstrap intervals, query identities and gallery identities are archived. Aggregate statistics replay exactly from exported tensors.

[Protocol](ENCODER_NEIGHBORHOOD_PROTOCOL.md) · [verification](results/encoder-neighborhood/remote-snapshot/verification.json). Evidence SHA-256: `a9e6fc28d70abed15da0b15f14e0135cff0ee284117aa5f7a5fd9314d44aaaa3`. Novelty boundary: [MARC](https://arxiv.org/abs/2609.23409) already separates retrieval and prediction encoders. Swapping the neighbor encoder alone remains low novelty.