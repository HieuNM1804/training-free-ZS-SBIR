Full benchmark; softmax(cosine) over selected top-k, beta=1.

| k | Sketchy Ext1 mAP (%) | Sketchy Ext2 mAP@200 (%) | TU-Berlin mAP (%) |
|---:|---:|---:|---:|
| 2 | 61.5786 | 63.9091 | 64.7003 |
| 4 | 63.2996 | 66.2638 | 63.8930 |
| 8 | 62.4636 | 67.5059 | 62.9008 |
| 16 | 61.4730 | 66.7907 | 62.0585 |
| 32 | 60.5040 | 64.0290 | 60.5074 |
| 64 | 59.2987 | 61.8056 | 59.4384 |
| 128 | 57.4530 | 60.2749 | 57.1614 |

601-word baseline semantic selection and text output transform retained. Text weight 1; transport weight 0. Query formed exclusively from selected text vectors. Sketch only selects text and determines softmax weights. No transport matrices accessible in query model. No WordNet, final sketch residual, training, or augmentation. Official KD-SBIR splits and evaluator. User-requested unseen sweep, not untouched-test selection.
