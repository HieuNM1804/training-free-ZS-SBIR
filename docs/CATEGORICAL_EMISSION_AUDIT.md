# Shared emissions fail even with known class identity

This supplementary audit uses true labels for diagnosis, never for retrieval construction. All arithmetic ran on offline Kaggle without gradients, fitting or training. Every image emits the argmax of its existing semantic distribution; sketch probabilities average two views. Per-class word histograms use the existing drawing/photo prompt banks with scale100.

| Measurement | Ext1 | Ext2 | TU |
|---|---:|---:|---:|
| All-sample median cross-domain JS divergence | 0.1760 | 0.2100 | 0.1915 |
| All-sample same-class pairs with positive merge factor | 1/25 | 0/21 | 5/30 |
| Balanced median cross-domain JS | 0.1935 | 0.2299 | 0.2122 |
| Balanced median sketch-half JS | 0.0635 | 0.0609 | 0.1250 |
| Balanced median photo-half JS | 0.0375 | 0.0344 | 0.0772 |
| Balanced classes with cross JS above mean within-domain JS | 25/25 | 21/21 | 28/30 |

Balanced comparisons use m=floor(min(number of sketches, number of photos)/2) per group within each class, with seed137 and disjoint halves. Cross divergence compares the first sketch and photo halves; within-domain divergences compare their two halves. This is one fixed sample split, not repeated resampling of images. The class-bootstrap 95% intervals for mean cross-minus-within JS are [0.132,0.218], [0.170,0.280] and [0.094,0.192]. They quantify variation over classes for that fixed split.

The full-data shared-categorical merge test rejects nearly all true class pairs because it assumes a common emission distribution across domains. Its result depends on sample size: balanced counts yield positive factors for 2/25, 0/21 and 14/30 true pairs. This dependence is reported explicitly. The balanced JS comparisons show that sample-count imbalance alone does not explain the observed domain difference.

The evidence is specific to the top-word emission model and current prompt banks. It does not prove calibrated posterior distributions, identify the cause of each mismatch, or imply that arbitrary distribution correction will improve retrieval. It provides a concrete reason the preceding categorical coupling can fail even when group identity is known.

Independent entropy arithmetic reproduces SciPy JS within 5.56e-16. Class count totals reproduce 14,179/12,694/2,130 queries and 17,100/12,552/27,262 gallery items. Source, per-class count matrices, fixed splits' statistics, partition word profiles and verification are archived. [Verification](results/categorical-emission/remote-snapshot/emission-verification.json). Archive SHA-256: `d9d16f5657a32de4b874385fa8e49280fddf7156f061eb0933ec7919ca799c27`. This supplement is separate from the earlier categorical-control archive.
