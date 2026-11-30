# Full confirmation: strong control, contribution still unproven

This is a low-novelty Bayesian tree-cut control, not a proposed contribution. All partition choices were frozen before this confirmation. All queries are used without labels to construct partitions, so the protocol is transductive. No gradients, training, fitted encoder parameters, or donor64 stacking are used.

| Full benchmark | Sketchy Ext-1 mAP | Sketchy Ext-2 mAP@200 | TU-Berlin mAP |
|---|---:|---:|---:|
| Semantic | 75.342 | 72.687 | 73.459 |
| Frozen computational atoms | 79.886 | 77.021 | 76.914 |
| Independent Bayesian cut | 80.784 | 78.748 | 77.305 |
| Previously verified donor64 | 80.137 | 75.729 | 78.132 |

The cut adds +5.442/+6.061/+3.845 points over semantic and +0.897/+1.728/+0.390 over the frozen atoms. It adds +0.647/+3.019/−0.827 over donor64. Thus much of the gain already comes from grouping; the Bayesian cut has a smaller incremental contribution and does not reach the TU target.

Class-macro bootstrap95% intervals for cut minus semantic are [1.217,10.931], [0.488,11.428], and [−1.022,9.307]. Intervals for cut minus donor64 are [−2.524,4.474], [−3.481,8.586], and [−6.071,4.151]. These intervals are conditional on the fixed evaluated classes and partitions, not independent replications or proof of superiority across datasets. Query-wise standard errors and individual AP values are archived.

Full query counts are14,179/12,694/2,130 and gallery counts17,100/12,552/27,262. Every metric row was compared with the original evaluator; maximum AP discrepancy2.981e-7, precision discrepancy0. All original768 pilot query AP values match exactly in the full run. Partition hashes, full query-path hashes, gallery labels and query labels were verified against prior artifacts. All numerical work ran on offline Kaggle using the two supplied T4s.

Keep this as a stronger research control. It does not satisfy the methodological novelty requirement, does not establish a new cross-domain principle, and does not justify choosing a different best method for each dataset. The overall goal remains incomplete.

[Protocol](INDEPENDENT_CUT_PROTOCOL.md) · [Verification](results/independent-cut/remote-snapshot/verification.json). Archive SHA-256: `99fb85b106b7f955846b73ee76d40d8f0db51c706068ba4f294316063c3d2d16`.
