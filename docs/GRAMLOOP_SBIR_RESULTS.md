# GramLoop transfer: no distinct Gram-gate benefit

This is a low-novelty transfer to frozen CLIP B/32, not a new contribution or a reproduction of the original DINOv3 dense-prediction setting. All numerical work ran on offline Kaggle without training, gradients or parameter updates. The fixed pilot uses256 queries per split against complete galleries.

| Query condition | Ext1 | Ext2 | TU |
|---|---:|---:|---:|
| Native | 73.250 | 73.873 | 73.577 |
| Two ungated replays | 59.722 | 59.212 | 53.997 |
| Gram gate | 74.264 | 73.757 | 74.192 |
| Uniform per-image gate | 74.319 | 73.389 | 74.414 |
| Position-shifted Gram gate | 74.335 | 73.758 | 74.582 |

Gram gating changes mAP by +1.014/-0.116/+0.615 points versus newly encoded native. The position-shifted gate is equal or better on all splits, and uniform gating is better on Ext1 and TU. The improvement over ungated replay does not establish a contribution from correct spatial Gram alignment. This fixed adaptation fails both the desired gain and the matched-control requirement; no window, gate-strength or replay-count sweep follows.

The transfer maps the original40-block window21:23 to CLIP zero-indexed blocks6:7, retaining two replays and the released alpha0.56. That alpha is explicit in the code configuration, although omitted from the simplified paper formula. CLIP ln_post on patch states is a documented transfer assumption. The original task head and semantic gallery remain unchanged.

Native custom forward matches exactly; parameter hashes are unchanged. Independent NumPy drift/gate errors are below5.84e-9/2.81e-7. Zero-update identity and identical-Gram gate fixtures pass. Cached baseline AP replays exactly; small native-cache rank differences are retained in the verification file. The first bundle attempt preceded completion of TU and failed on a missing report; the original workers subsequently completed, and only packaging was repeated.

[Protocol](GRAMLOOP_SBIR_PROTOCOL.md) · [Verification](results/gramloop-sbir/remote-snapshot/verification.json). Compact archive SHA-256: `665a729fa38488327de420a2bcbec8520a816308dd9c12a84966fa4f6b527694`. Per-query AP, sources, logs, matched comparisons and gate summaries are archived. Full features and gate tensors remain on Kaggle with hashes. The research objective remains unmet.
