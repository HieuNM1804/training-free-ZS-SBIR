# Fixed matching capacity: a restrictive correspondence assumption

This label-assisted diagnostic does not propose a method or report new retrieval performance. It evaluates the fixed partitions from the earlier coupled-tree control using all cached queries and gallery items. All arithmetic ran on offline Kaggle without gradients, training or new embeddings.

For each split, the table gives positive-pair coverage / precision in the privileged group pairs. The maximum one-to-one correspondence uses true labels, whereas the original diagonal correspondence is the one selected by the frozen semantic evidence.

| Correspondence on coupled partitions | Sketchy Ext1 | Sketchy Ext2 | TU-Berlin |
|---|---:|---:|---:|
| Original paired group IDs | 43.95 / 75.31 | 29.77 / 75.73 | 49.57 / 78.00 |
| Best one-to-one, oracle | 55.06 / 83.41 | 46.07 / 78.09 | 53.60 / 77.58 |
| Best photo group per sketch group, oracle | 68.76 / 81.13 | 61.09 / 75.17 | 61.40 / 70.74 |
| All matching dominant-class group pairs, oracle | 82.17 / 82.37 | 77.16 / 75.99 | 78.02 / 80.35 |

The coupled partitions contain 50/48/56 groups on each side. The exact same-class pair totals are 9,710,045 / 7,664,486 / 1,930,390. These are coverage ceilings only for fixed partitions and the stated one-to-one constraint. They are not ceilings on mAP, because positives outside the privileged pairs remain retrievable later in a ranking. The row-independent and dominant-class alternatives also use labels; their values are diagnostic, not achievable-method claims.

The result separates two issues: imperfect semantic pairing and a restrictive group-capacity assumption. Correcting pairing alone cannot provide complete positive-pair coverage on these partitions. It does not prove that any unlabeled many-to-many algorithm will improve retrieval, nor that such an algorithm would be novel. A replacement needs its own label-free evidence and comparison with hierarchical co-clustering and probabilistic entity matching.

Grouped pair counts match explicit sample-pair enumeration on the fixture; the assignment optimum matches all 24 injective correspondences in a rectangular fixture. Full pair totals match class-count products. Fixed query/gallery identities replay exactly. Counts, masks and sources are archived. [Protocol](MATCHING_CAPACITY_PROTOCOL.md) · [Verification](results/matching-capacity/remote-snapshot/verification.json). Archive SHA-256: `0ad7f5cd94540a02751baaf0d9c1d54b1b4729d4476b9e9041609387c5b4b66c`.
