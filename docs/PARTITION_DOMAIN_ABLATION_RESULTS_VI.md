# Attribution of the frozen grouping control

This is an ablation of a low-novelty transductive control, not a new method. Partitions, text banks, query IDs and gallery ordering are unchanged. All numerical work ran on offline Kaggle, without training, gradients or encoder updates.

| Pilot768, full gallery | Ext-1 mAP | Ext-2 mAP@200 | TU mAP |
|---|---:|---:|---:|
| Semantic | 74.054 | 74.645 | 72.019 |
| Sketch grouping only | 77.164 | 76.772 | 75.449 |
| Photo grouping only | 79.199 | 78.386 | 76.781 |
| Both domains grouped | 81.366 | 79.907 | 76.257 |

Photo grouping contributes more than sketch grouping when each is added separately. Adding sketch grouping after photo grouping gives +2.167/+1.520/−0.525 points. The class-macro bootstrap intervals for these increments all contain zero. The query-average factorial interaction is −0.943/−0.607/−3.954 points; its class-macro bootstrap95% intervals are [−3.062,0.774], [−7.596,2.960], and [−6.497,−1.662]. The TU interaction is negative under this conditional class-resampling analysis. It does not prove that every grouping method must fail on TU.

The score before tie-breaking is exactly a dot product of partition-averaged semantic vectors. Independently marginalizing the two partitions would still factorize into two averaged smoothing operators. This observation limits a novelty claim based only on replacing a hard cut with posterior averaging. A new contribution would need a substantively different inference mechanism and evidence beyond this attribution.

Baseline and both-domain AP replay exactly match the earlier pilot. Group means match explicit FP64 member averages on checked groups within7.011e-7. Every AP/precision row was verified against the original evaluator within2e-6. Source and partition hashes match, and the factorial interaction was independently recomputed from saved AP with zero discrepancy.

These pilot values must not replace the full-benchmark values80.784/78.748/77.305 already reported for the same both-domain control. [Full confirmation](INDEPENDENT_CUT_RESULTS_VI.md) · [Protocol](PARTITION_DOMAIN_ABLATION_PROTOCOL.md) · [Verification](results/partition-domains/remote-snapshot/verification.json). Archive SHA-256: `d6c09d9ea7f143b174fc3b41b8ee370f9b3dae183dc5881ab6346f9e86df669d`.
