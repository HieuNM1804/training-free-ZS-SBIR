# ZERO with target names: improvement is not consistent

The target-name adaptation is not selected. It has low novelty and does not improve both Sketchy splits. The change from the earlier601-word control is justified by the newly authorized target class list and the sketch-side oracle finding; it does not rescue the voting mechanism.

| Fixed256-query pilot; complete galleries | Ext1 | Ext2 AP@200 | TU |
|---|---:|---:|---:|
| Native two-view closed semantic | 82.825 | 77.990 | 83.986 |
| Native hard class | 81.016 | 77.987 | 82.220 |
| Author standard single view | 82.969 | 77.956 | 83.996 |
| Mean of64 views | 83.931 | 75.282 | 83.134 |
| Mean of selected19 views | 84.919 | 76.051 | 85.565 |
| ZERO vote distribution | 84.533 | 75.657 | 85.538 |
| Mean of largest19 crops | 85.100 | 77.221 | 85.278 |
| Mean of random19 views | 84.440 | 76.042 | 83.805 |
| ZERO hard class | 83.585 | 75.658 | 85.340 |

ZERO changes mAP by+1.707/-2.333/+1.552 versus native. Class-bootstrap95% intervals are[-1.057,4.880], [-4.542,-0.359], [-1.730,4.674]. It is below averaging its selected views on all three splits, although those paired intervals include zero. The largest-crop control beats ZERO on both Sketchy splits. No best-per-dataset combination, retention sweep, temperature sweep or donor fusion follows.

Class repairs/harms versus native are12/5,1/7,13/6. On the56 incorrectly classified Ext2 sketches, the true class appears as the predicted class in at least one of64 views for38 sketches, but survives entropy selection for only23. The selected views' average fraction voting for the true class is7.14%. These retrospective counts explain a limitation of this voting scheme; they do not establish that a label-free view selector could recover the oracle opportunity. Crop presence is not proof of semantic sufficiency or a guaranteed retrieval gain.

The augmentation is the exact released ZERO construction, checked against author source. Both Sketchy feature caches were reused after fixing evaluation, with exact first-query64-view replay; TU was newly encoded. The maximum independent standard-view batch discrepancy is3.43e-7. All parameters remain frozen with identical before/after hashes. Output distributions and selection reproduce exactly from saved features. All9 conditions pass canonical AP/precision checks. Native AP matches the full archive within2.99e-7.

The initial Ext1 evaluation stopped at baseline replay because computing the matrix product after selecting256 queries differs numerically from the archived full-batch calculation. The final code follows the full-batch operation order and keeps the original2e-6 gate. Initial source/logs and the initial Ext2 output are retained. In the same repair, crop controls use exactly the same logit-operation order as the voter, and class-level repaired/harmed counts receive separate field names from AP-level counts. No failed result is silently promoted.

Vote ties occur for1/2/1 queries. The released fallback with integer-complement behavior is instrumented but is never invoked on this cohort; the greedy remaining-view rule resolves all observed ties. Thus that fallback defect does not explain these results.

[Protocol](ZERO_TARGET_PROTOCOL.md) · [Verification](results/zero-target-control/remote-snapshot/verification.json) · [Prior-art scope update](ADDITIONAL_PRIOR_ART_BOUNDARIES.md). Reference: [ZERO, NeurIPS2024](https://github.com/FarinaMatteo/zero), revision c609f7c27bd83a9c898c5bb0256f8272e4d973e3. B/32, fixed scale100, drawing/photo templates and vote-vector retrieval remain stated adaptations. Archive SHA256:07c446ed9a06582427fe18bce179df6e6e49c98c624642373e4d35327bca73ca. Raw64-view embeddings remain on Kaggle with hashes; compact outputs, coordinates, diagnostics and metrics are archived. No training, gradients or instance labels in construction. The scientific goal remains incomplete.
