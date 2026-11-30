# CHiLS hierarchy adaptation: negative result

This is a low-novelty adaptation, not a new method or a full paper replication. It uses the released CHiLS confidence rule with WordNet-derived child sets under the 601 original public concepts. All numerical work ran on offline Kaggle, without gradients, training, parameter fitting or new checkpoints.

| Pilot 768; complete galleries | Ext-1 | Ext-2 mAP@200 | TU |
|---|---:|---:|---:|
| Native semantic baseline | 74.054 | 74.645 | 72.019 |
| Parent-only scale 200 | 72.832 | 69.698 | 70.041 |
| CHiLS parent and maximum child | 73.314 | 70.102 | 71.767 |
| Maximum child only | 62.521 | 58.020 | 58.981 |
| Permuted child assignment | 36.426 | 41.103 | 38.571 |

The fixed hierarchy contains 3,980 public child words, with exactly the same map across benchmarks. It beats the doubled-scale control but underperforms the native semantic baseline on every benchmark. Correct child-parent assignment matters relative to random assignment, yet that alone does not establish a useful improvement over the baseline. No full-query confirmation or parameter sweep follows this negative result.

After normalization over parent coordinates, the published child-probability times parent-probability rule with maximum-child aggregation equals softmax(parent logits plus the maximum child logit). The actual archived author function verifies this identity on a float64 fixture, with error 1.110e-16. A scale-200 control separates hierarchy effects from the trivial temperature change that occurs when parent and child logits coincide. The permutation preserves child-group sizes. First-sense WordNet mapping, single nearest-ancestor assignment and omission of unmatched words limit the conclusion to this explicit adaptation.

Baseline per-query AP replay is exact on all benchmarks. Independent metric checks differ by at most 2.384e-7. Query order, gallery labels, finite AP and means were checked; maps, source, logs and per-query tensors were exported and hashed. No image grouping, KNN, reranking or additional score fusion is used.

[Protocol](CHILS_SBIR_PROTOCOL.md) · [verification](results/chils/remote-snapshot/verification.json) · [author implementation](https://github.com/acmi-lab/CHILS). Evidence ZIP SHA-256: `ac3b88d1482f7d6fee85907057aaf2f4c034aea89d6f7842a9dfdb64e7ce0078`.