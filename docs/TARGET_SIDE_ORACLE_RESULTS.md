# Residual closed-vocabulary error is predominantly on the sketch side

This is an oracle diagnostic, not a method or a deployable score. It uses authorized true instance labels directly in three ranking conditions. The native condition uses target names only. All calculations ran on offline Kaggle with cached frozen CLIP B/32 features, no gradients, training or fitting.

| Same768 queries, complete galleries | Ext1 | Ext2 AP@200 | TU |
|---|---:|---:|---:|
| Closed target-name semantic | 84.670 | 76.158 | 82.227 |
| True sketch class; native photo posterior | 98.875 | 99.754 | 94.758 |
| Native sketch posterior; true photo classes | 86.090 | 76.302 | 86.215 |
| Both sides use true classes | 100.000 | 100.000 | 100.000 |

The query-oracle advantage over gallery oracle is12.785/23.452/8.543 points, with class-bootstrap95% intervals[7.429,18.249], [14.746,34.704], [1.546,15.205]. This supports prioritizing sketch category inference within this fixed readout. It does not prove that raw-image information is recoverable, that an intervention can recover it, or that gallery improvement is irrelevant. TU retains a substantial gallery-side limitation.

On Ext2, the586 queries whose native top class is correct already achieve99.758 AP@200 on average; the182 incorrect queries achieve0.171. Supplying their true class raises the latter to99.723. Gallery labels alone leave the incorrect-query subset at0.000. The wrong first choice is the important failure stratum here; uniform sharpening without correcting it is not supported by this audit.

| Recognition on all supplied samples, not retrieval mAP | Ext1 | Ext2 | TU |
|---|---:|---:|---:|
| Sketch top1 accuracy | 83.652 | 75.658 | 82.394 |
| Sketch top2 recall | 90.296 | 88.861 | 92.817 |
| Sketch top5 recall | 96.185 | 96.746 | 96.808 |
| Photo top1 accuracy | 94.591 | 92.073 | 94.219 |

High top5 recall identifies a candidate-disambiguation question, but does not establish a training-free selector. It must not be converted into a predicted mAP gain or novelty claim. Earlier context marginalization, noun search and internal intervention failures still constrain any proposal.

Native closed AP matches the full archive on these indices within2.99e-7. Every condition passes canonical evaluator comparison. An independent class-block formula reproduces gallery-oracle AP within5.91e-8 and precision exactly on all768 queries per split; no cross-class score ties required exclusion. Both-label retrieval is exactly perfect. Source hashes, path/label order, normalization and per-query means were checked.

[Protocol](TARGET_SIDE_ORACLE_PROTOCOL.md) · [Verification](results/target-side-oracle-audit/remote-snapshot/verification.json). Archive SHA256:9d3cf7f10d9824a26b25e7d5803e577446e463c668c69a1c5dba255bba221e7b. Code, reports, query posteriors, labels and per-query metrics are archived. Larger photo tensors remain at/kaggle/working/clip-rank/target-side-oracle-audit with hashes in verification.json. No method is selected or validated by this diagnostic alone.
