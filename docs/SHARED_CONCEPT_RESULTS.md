# Shared-concept agglomeration: no useful coupling effect

The finite-concept Bayesian agglomeration control does not support a new cross-domain contribution. It is transductive and low novelty. All inference and numerical evaluation ran on offline Kaggle without gradients, training or parameter fitting.

| Fixed condition, 768 pilot queries | Ext1 | Ext2 | TU |
|---|---:|---:|---:|
| Semantic baseline | 74.054 | 74.645 | 72.019 |
| Previous independent tree cut | 81.366 | 79.907 | 76.257 |
| Independent unrestricted agglomeration | 81.294 | 81.598 | 75.484 |
| Joint agglomeration, semantic group readout | 81.294 | 81.598 | 75.484 |
| Joint agglomeration, identity priority | 76.085 | 75.004 | 75.353 |
| Shuffled concepts, semantic group readout | 81.368 | 81.598 | 75.529 |
| Shuffled concepts, identity priority | 73.042 | 71.054 | 70.996 |

Joint and independent agglomeration produce identical within-domain partitions on both Sketchy splits, and their per-query AP values are exactly equal. TU changes the query partition but not the gallery partition; its gain over independent agglomeration is only 0.000499 points. This is not evidence of useful cross-domain repair. The change on TU is real at the partition level, so its small gain is not described as purely numerical noise.

The shuffled construction retains the gains of semantic group pooling. Using inferred group identity directly performs worse than the semantic group readout on all three splits. Thus the positive baseline deltas cannot be assigned to the proposed coupling. The earlier capacity diagnostic remains valid, but removing one-to-one constraints with this evidence model is insufficient.

## Posterior audit

Writing p_A = softmax(v_A), the merge factor is exactly log(601) + log(sum_w p_A(w)p_B(w)). This is a log-transformed posterior dot product, not an independent new semantic principle. Direct evidence and this expression agree within 1.82e-12 across all cross-domain atom pairs.

On Ext1, 95.08% of query atoms and 100% of photo atoms have maximum posterior above 0.999. Ext2 proportions are 96.43% and 94.74%; TU proportions are 70.49% and 97.47%. The sign of the initial cross-domain merge factor agrees with equality of the top concept for 100%, 99.953% and 99.502% of atom pairs. This numerical concentration explains the limited ability of the finite-concept coupling to change decisions. It does not establish calibration against ground-truth categories, and reducing temperature would not by itself establish a new contribution.

The supplementary [posterior audit](results/shared-concept/posterior-audit.json) was run separately on Kaggle after the archive below. Its source is retained in research/shared_concept/posterior_audit.py; it is not part of that earlier archive.

Baseline and previous independent-tree AP replay exactly. Explicit finite evidence, known same/different-concept fixtures, offset invariance, telescoping merge gains and final pairwise local optimality checks pass. The greedy algorithm has no global-optimum guarantee and its prior depends on the atom discretization. No full benchmark run or hyperparameter sweep follows this failed contribution test.

[Protocol](SHARED_CONCEPT_PROTOCOL.md) · [Verification](results/shared-concept/remote-snapshot/verification.json). Archive SHA-256: `79685c55d1280d916ddcaa8792a57e1c47455e31d262b00d7a7cd9b7d4ceaea7`. Source, merge traces, partitions and per-query AP are preserved. The research objective remains unmet.
