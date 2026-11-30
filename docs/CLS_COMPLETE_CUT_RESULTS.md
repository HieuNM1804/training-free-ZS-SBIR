# Complete CLS feedback removal is strongly harmful

The fixed intervention is rejected. It does not support removing CLS feedback as a remedy for sketch category errors. This is a causal-path diagnostic on a frozen model, not a new method. Generic separation of class and patch processing already has prior art, including [CaiT](https://arxiv.org/html/2103.17239v2).

|256-query pilot, closed class vocabulary, native full gallery | Ext1 | Ext2 AP@200 | TU |
|---|---:|---:|---:|
| Cached semantic | 82.825 | 77.990 | 83.986 |
| Native forward | 82.825 | 77.990 | 83.986 |
| Remove CLS values only | 76.038 | 65.163 | 73.833 |
| Remove complete CLS-to-patch edges | 18.122 | 16.431 | 16.758 |
| Remove patch-self edges, same edge count | 80.775 | 74.072 | 82.753 |

Complete removal includes the CLS key's role in softmax normalization. It differs from the earlier value-only branch, which keeps those probabilities. All blocks0–10 are modified; no layer or gain search follows this result. The terminal block supplies an exact structural-null control.

On256 separately sampled photos per split, classification accuracy falls from93.359/91.797/94.141 to6.250/9.766/7.813 under complete CLS removal. Sketch top1 falls from80.859/78.125/84.375 to12.500/16.406/10.547. The failure is therefore not specific to sketch recognition. This does not imply that every selectively modified CLS path must fail, or that CLS feedback is universally required by all possible architectures. It shows strong dependence of this pretrained model on the tested paths.

Equal edge count is not equal intervention strength. Native patch-to-CLS attention means vary substantially with layer and domain; for example block0 gives0.271/0.270/0.313 for sketches and0.442/0.436/0.467 for photos, while block9 gives0.491/0.497/0.480 versus0.431/0.439/0.397. There is no uniform excess of CLS attention in sketches across depth. The patch-self control is not matched in removed mass. Catastrophic disruption therefore cannot be interpreted as proof that the CLS message carries only correct semantic content, or that normalization alone explains the failure.

The value-removal and complete-removal identities agree with direct masked-softmax calculations on a float64 fixture within4.45e-16. Separately, native PyTorch attention masks were applied without the output-correction hook on32 sketches and32 photos per split. Their final features match the full- and self-cut hooks within1.55e-6. This validates the implementation on those samples, not a full independent re-encoding of every query. Last-block-only intervention leaves final CLS exactly unchanged. Batch/single-sample checks pass, and native features reproduce cache within2e-6.

Canonical evaluator comparisons pass for all15 retrieval conditions. Cached baseline AP matches the full archive within2.99e-7. Newly encoded native mean AP differs from cached by-0.000209/0.000000/-0.000005 points; near-tie sensitivity is retained rather than called bitwise identity. Parameter hashes are unchanged. Instance labels enter only measurements; target class names are the authorized text input.

[Protocol](CLS_COMPLETE_CUT_PROTOCOL.md) · [Verification](results/cls-complete-cut-audit/remote-snapshot/verification.json). Archive SHA256:8f29c6e844112598680adc3eb4a5e073b1ebb9978e03e3b2f3edd63cb7749f1f. Source, logs, class metrics, attention summaries and per-query retrieval metrics are exported; raw intervention features remain on Kaggle with hashes. All numerical work ran on offline Kaggle, two T4s, without gradients or training. The methodological-novelty objective remains unmet.
