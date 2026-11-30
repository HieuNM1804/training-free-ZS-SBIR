# Integrated categorical control: coupling rejected

The alternative observation model does not provide a useful cross-domain contribution. This is a low-novelty transductive control; all inference and numerical verification ran on offline Kaggle without gradients, training or parameter fitting.

| Fixed condition, 768 pilot queries | Ext1 | Ext2 | TU |
|---|---:|---:|---:|
| Semantic baseline | 74.054 | 74.645 | 72.019 |
| Previous independent tree cut | 81.366 | 79.907 | 76.257 |
| Independent categorical agglomeration | 80.976 | 78.776 | 75.726 |
| Joint categorical agglomeration, semantic group readout | 80.019 | 78.771 | 75.785 |
| Joint categorical agglomeration, identity priority | 74.078 | 74.682 | 73.381 |
| Shuffled concepts, semantic group readout | 80.976 | 78.776 | 75.726 |
| Shuffled concepts, identity priority | 74.054 | 74.645 | 72.019 |

Joint minus independent gains are -0.956809, -0.004605 and +0.058837 mAP points. The shuffled construction produces within-domain partitions equivalent to independent agglomeration on all three datasets, and its semantic readout has identical AP. The improved baseline scores therefore do not establish a coupling contribution. Direct group-identity priority also fails to match the group semantic readout.

The conjugate evidence agrees with sequential predictive probabilities in a fixture. Known same-word and disjoint-word fixtures, objective telescoping and pairwise local optimality checks pass. Baseline and previous independent-tree AP replay exactly. This observation model avoids the old DP root-collapse prior, but that correction does not itself supply novelty or the requested improvement. No full run or parameter sweep follows.

[Protocol](CATEGORICAL_CONCEPT_PROTOCOL.md) · [Verification](results/categorical-concept/remote-snapshot/verification.json). Source, partitions, traces, paired class-bootstrap intervals and per-query AP are archived. SHA-256: `06fadb814b120d373135ea39509cdb13280c741c0a27935d24ff49969b544c07`. The research objective remains unmet.
