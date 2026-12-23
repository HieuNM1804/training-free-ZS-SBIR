Full benchmark; softmax(beta*cosine) over fixed top-k=8. beta_i=2+98*i/19, i=0,...,19; no rounding in computation.

| beta | Sketchy Ext1 mAP (%) | Sketchy Ext2 mAP@200 (%) | TU-Berlin mAP (%) |
|---:|---:|---:|---:|
| 2.000000 | 62.8233 | 67.6678 | 63.2765 |
| 7.157895 | 64.5451 | 68.3362 | 65.1205 |
| 12.315789 | 65.7617 | 68.7079 | 66.5162 |
| 17.473684 | 66.4183 | 68.8242 | 67.3626 |
| 22.631579 | 66.6827 | 68.7523 | 67.8191 |
| 27.789474 | 66.6970 | 68.5548 | 68.0269 |
| 32.947368 | 66.5595 | 68.2842 | 68.0830 |
| 38.105263 | 66.3356 | 67.9604 | 68.0438 |
| 43.263158 | 66.0628 | 67.6160 | 67.9420 |
| 48.421053 | 65.7638 | 67.2785 | 67.7957 |
| 53.578947 | 65.4541 | 66.9341 | 67.6255 |
| 58.736842 | 65.1435 | 66.6077 | 67.4402 |
| 63.894737 | 64.8382 | 66.3001 | 67.2474 |
| 69.052632 | 64.5419 | 65.9900 | 67.0526 |
| 74.210526 | 64.2576 | 65.6973 | 66.8620 |
| 79.368421 | 63.9866 | 65.4200 | 66.6754 |
| 84.526316 | 63.7296 | 65.1605 | 66.4943 |
| 89.684211 | 63.4871 | 64.9074 | 66.3215 |
| 94.842105 | 63.2582 | 64.6773 | 66.1559 |
| 100.000000 | 63.0428 | 64.4593 | 65.9993 |

601-word baseline semantic selection and text output transform retained. Text weight 1; transport weight 0. Query formed exclusively from selected text vectors. Sketch only selects text and determines softmax weights. No transport matrices accessible in query model. No WordNet, final sketch residual, training, or augmentation. Official KD-SBIR splits and evaluator. User-requested unseen sweep, not untouched-test selection.
