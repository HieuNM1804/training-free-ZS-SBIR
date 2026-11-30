# ZERO transfer: no useful voting gain

This is a low-novelty transfer of ZERO to the existing601-word semantic retrieval bank, not a reproduction of its classification setting. All preprocessing, inference, scoring and numerical verification ran on offline Kaggle using frozen CLIP B/32 without gradients or training.

| Fixed condition,256 pilot queries/full gallery | Ext1 | Ext2 | TU |
|---|---:|---:|---:|
| Cached two-view semantic baseline | 73.250 | 73.873 | 73.577 |
| Author standard single view | 72.984 | 73.167 | 72.762 |
| Mean of64 view probabilities | 74.097 | 73.578 | 73.087 |
| Mean of19 lowest-entropy views | 74.714 | 74.590 | 74.453 |
| ZERO voting over those19 views | 70.805 | 70.945 | 69.572 |
| Mean of45 remaining views | 72.211 | 72.022 | 69.622 |

ZERO changes mAP by -2.445/-2.928/-4.005 points. Selected-view probability means improve by +1.464/+0.718/+0.876 points, with class-bootstrap intervals containing zero; these values do not meet the requested improvement or establish novelty. No full run, view-count sweep or temperature sweep follows this voting result.

There are10/11/8 tied queries. None invokes the released fallback that complements integer indices, so that source quirk does not explain the observed losses. The bug is demonstrated only by a synthetic fixture and is preserved rather than silently corrected. The AST-extracted author voting code is used directly. Its finite-temperature filtering is fixed at scale100 for compatibility with this baseline, whereas the original wrapper reads temperature from the checkpoint. The normalized word vote vector is an explicit retrieval adaptation.

Selected crops have mean area fractions0.6467/0.6381/0.6682, versus0.4192/0.4228/0.4101 for remaining crops. This association motivates a separate size-selection control; it does not itself prove that crop size explains the entropy selection effect.

The instrumented augmentation matches the author transform exactly. Replaying saved view embeddings through the voting readout gives zero error for the checked queries. Native standard-view batch consistency, unchanged model parameter hashes, baseline per-query AP identity and independent metric checks pass. Raw view features remain on Kaggle with hashes; compact crop records, entropies, votes, AP and sources are archived.

[Protocol](ZERO_SBIR_PROTOCOL.md) · [Verification](results/zero-sbir/remote-snapshot/verification.json). Archive SHA-256: `f76acebbe25ad2d410e594bcf1031210371c7868b087f541d1d46486e9fe1ce8`. This control is not selected as the new method. Main research objective remains unmet.
