# Fixed-concentration spherical evidence does not transfer between domains

Low-novelty prior-art control, not a proposed contribution. The frozen visual observations use an integrated von Mises–Fisher likelihood, concentration100 and DP concentration1 on the verified FINCH hierarchy. Means are integrated analytically; there is no gradient, parameter fitting or CLIP update.

| Pilot condition | Sketchy Ext-1 mAP | Sketchy Ext-2 mAP@200 | TU-Berlin mAP |
|---|---:|---:|---:|
| Semantic | 74.054 | 74.645 | 72.019 |
| FINCH level0 | 77.898 | 77.323 | 76.083 |
| Spherical MAP cut | 10.969 | 22.930 | 8.359 |
| Permuted-observation cut | 74.054 | 74.645 | 72.019 |

All conditions use the same768 pilot queries and full galleries. Selected sketch/photo group counts are1/35,3/28,1/45. Permuted observations select a single group in both domains, so native tie-breaking reproduces the baseline. The continuous observation model avoids the categorical model's algebraic inevitability, but its fixed common concentration still produces grossly different partitions across domains. These results do not establish that changing concentration would solve cross-domain correspondence or provide novelty. Stop this adaptation without a parameter sweep.

All inference and checks ran on offline Kaggle. The spherical normalizer matches the three-dimensional closed form within1.78e-15; numerical sphere integration and exhaustive enumeration of five tree cuts match the integrated likelihood, MAP and summed evidence. Every AP/precision row was checked against the original evaluator. Baseline and level0 replay errors remain below2e-6. Source hashes match the recorded manifest.

The first run failed its singleton fixture because NumPy treated a single-element Tensor index as scalar indexing. The corrected implementation converts indices to NumPy arrays. Failed logs and partial tensors remain in `failed-singleton-index`; only the corrected run is reported above.

[Protocol](SPHERICAL_PARTITION_PROTOCOL.md) · [Verification](results/spherical-partition/remote-snapshot/verification.json). Archive SHA-256: `85bb341ed0798a238edc510f8a06a524956197c2f47f32f9b32021034b0feb95`.
