# TDA semantic stream: negative result and order sensitivity

Low-novelty adaptation of TDA CVPR2024, not a proposed contribution. Fixed author ImageNet cache parameters,601 bridge words, original/flip sketch views, separate sketch/photo caches. The current sample enters the cache before inference. All cache decisions use unadapted CLIP predictions; no labels, gradients, training or parameter updates.

| Pilot768, full gallery | Ext-1 mAP | Ext-2 mAP@200 | TU mAP |
|---|---:|---:|---:|
| Semantic | 74.054 | 74.645 | 72.019 |
| Positive cache only | 74.007 | 73.017 | 69.689 |
| Negative cache only | 72.073 | 73.757 | 69.634 |
| Full TDA | 72.689 | 73.834 | 68.065 |
| Full TDA, reversed stream | 70.815 | 69.994 | 67.895 |

Full TDA changes mAP by−1.365/−0.811/−3.954 points. Reversing the fixed seed42 stream changes scores again although final cache item counts agree. Online outputs depend on the history available at each image. This is explicitly history-dependent and transductive relative to an independent-query baseline. It does not establish failure of the original TDA classification setting; the vocabulary, sketch views and retrieval endpoint differ.

Do not expand parameter searches or combine this control with donor64. No consistent gain or independent cross-domain mechanism supports development from this adaptation.

All numerical work ran on offline Kaggle. A48-step fixture directly compares cache insertion and logits with the author functions, changing only two FP16 casts to FP32: maximum error2.385e-7, positive/negative item counts exact. Each metric was independently replayed; baseline matches archived per-query AP within2e-6. Source hashes match the manifest. The first bundle attempt occurred before TU completed and produced no valid archive; the final archive includes all three completed splits.

[Protocol](TDA_STREAM_PROTOCOL.md) · [Verification](results/tda-stream/remote-snapshot/verification.json). Archive SHA-256: `c5a35dc2b0751b0aeb9b03e66ff186357e981c7aa0dfb55eefacc512e21ff5fa`.
