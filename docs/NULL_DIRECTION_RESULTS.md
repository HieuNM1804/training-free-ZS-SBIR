# Null-direction removal: causal hypothesis rejected for this intervention

This is a causal diagnostic in frozen CLIP B/32, not a new method. All inference and numerical evaluation ran on offline Kaggle without gradients, training or parameter fitting.

| Pilot 768, complete galleries | Ext-1 | Ext-2 mAP@200 | TU |
|---|---:|---:|---:|
| Cached semantic | 74.054 | 74.645 | 72.019 |
| Recomputed native | 74.054 | 74.645 | 72.019 |
| Null-direction removal | 73.337 | 74.188 | 70.991 |
| Matched unrelated rotation | 61.413 | 57.840 | 59.216 |

Removal harms all three benchmarks: -.717/-.457/-1.028 points relative to native. Its much smaller damage than the matched rotation indicates direction-specific sensitivity; it does not show that removal repairs semantic interpretation. The hypothesis that this fixed intervention produces useful improvement is rejected. No full-query confirmation, layer sweep or combination with smoothing is warranted by these results.

The direction comes from the most kurtotic white-canvas patch at block 10, position 48. Each patch retains its channel mean and centered norm. The control rotates by the same angle using a coordinate-rolled tangent direction. The FP64 fixture verifies perturbation-distance equality to 8.882e-16, norm preservation to 1.066e-14, inner-product equality to 3.411e-13, and zero-angle identity to 4.441e-16. These fixture checks do not claim exact FP64 arithmetic during the FP32 model forward.

Native features match the cache within 1.139e-6. Cached AP replay is exact. Native mean AP differences are below .000047 points; the largest per-query difference is .0003734 on Ext-2, consistent with rank changes near numerical ties. This difference is reported rather than hidden by a relaxed replay threshold. Independent metric comparisons agree within 2.385e-7. Parameters remain unchanged and gradients are absent. Raw feature files remain on Kaggle with hashes in verification.json.

[Protocol](NULL_DIRECTION_PROTOCOL.md) · [Verification](results/null-direction/remote-snapshot/verification.json). Evidence archive SHA-256: `1f5c1ffd9cd49f5debe2a8d46c0209e0c4913310e741f0424e93c80891affda8`. The earlier sparse-code observations remain descriptive evidence, not proof of a semantic absence detector.
