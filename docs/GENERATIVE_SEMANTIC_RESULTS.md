# Frozen caption evidence: negative pilot

This is a low-novelty diagnostic using an additional pretrained Florence-2-base model, not a new method or a complete Vision-by-Language reproduction. All model loading, generation, CLIP encoding and evaluation ran on offline Kaggle without gradients or training.

| Fixed 128 queries; complete galleries | Ext-1 | Ext-2 mAP@200 | TU |
|---|---:|---:|---:|
| Semantic baseline | 72.878 | 71.676 | 74.149 |
| Original-view visual | 29.487 | 38.046 | 30.713 |
| Caption versus photo visual | 66.959 | 63.847 | 62.546 |
| Caption semantic posterior | 72.401 | 65.427 | 70.143 |
| Shuffled caption semantic | 7.169 | 4.620 | 5.796 |
| Blank-image caption semantic | 5.200 | 6.431 | 4.694 |

Neither caption readout improves all benchmarks. Caption semantic changes mAP by -.477/-6.249/-4.006 points. The baseline is for the first 128 members of the previously fixed 768-query pilot, not the full benchmark. No full-query caption claim follows. The additional model and its pretraining corpus change the available resources; benchmark overlap is not established.

Retained examples show both correct nouns and wrong object commitments: a butterfly becomes a flower, a cup becomes a vase, a saw becomes a knife, and a raccoon becomes a man with a beard. Other examples retain the correct noun while adding unsupported context. A white canvas produces a laptop caption. These examples demonstrate model behavior, not a measured hallucination rate or a causal explanation for all retrieval errors. They justify separating noun identification from sentence readout in further diagnostics.

All 567 bounded transfer jobs succeeded. The assembled checkpoint matches its official SHA-256. Model loading reports no missing, unexpected or mismatched keys. Parameters remain unchanged, and the four repeated captions per split match across batch sizes. The official CLIP tokenizer vocabulary matches the cached vocabulary, and its text bank fixture differs by only 2.087e-7. Baseline AP replay is exact for all selected queries; independent metric checks pass. Every raw caption, token sequence, query identity and per-query metric is archived.

[Protocol](GENERATIVE_SEMANTIC_PROTOCOL.md) · [prior-art boundary](GENERATIVE_PRIOR_ART_BOUNDARY.md) · [verification](results/generative-semantic/remote-snapshot/verification.json). Evidence archive SHA-256: a9f0ade4b750c92462aa976e6f8f21aa9de30ea6093d0abdc869b2ce70778640. Florence parameter fingerprint: 5f22364a81aa2c2a135b6a8d81e7430158d85498bda3b131c02535a944d794cd.