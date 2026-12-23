Full benchmark; softmax(cosine) over selected top-k, beta=1.

| k | Sketchy Ext1 mAP (%) | Sketchy Ext2 mAP@200 (%) | TU-Berlin mAP (%) |
|---:|---:|---:|---:|
| 2 | 62.1633 | 64.4459 | 65.2699 |
| 4 | 64.0155 | 66.8724 | 64.5482 |
| 8 | 63.4650 | 68.1830 | 63.7048 |
| 16 | 62.7669 | 67.6412 | 63.0778 |
| 32 | 62.1761 | 65.3575 | 61.9016 |
| 64 | 61.4548 | 63.9457 | 61.3589 |
| 128 | 60.4262 | 63.6096 | 60.1246 |

Original 601-word baseline pipeline retained, including 0.9 text + 0.1 transport. Softmax weights sum to one, not k; relative transport strength therefore changes. No WordNet, final sketch residual, training, or augmentation. Official KD-SBIR splits and evaluator. User-requested unseen sweep, not untouched-test selection.
