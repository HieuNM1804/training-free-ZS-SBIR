# Independent photo memory: full confirmation

This is a low-novelty retrieval-space control, not a new cross-domain method. It adds a frozen DINOv2 ViT-S/14 encoder to construct the same 64-neighbor gallery memory. All numerical work ran on offline Kaggle; no gradients, training or fitted parameters were used.

| All queries; full galleries | Ext-1 mAP | Ext-2 mAP@200 | TU mAP |
|---|---:|---:|---:|
| Native semantic | 75.342 | 72.687 | 73.459 |
| CLIP donor64 | 80.137 | 75.729 | 78.132 |
| DINO donor64 | 80.512 | 75.952 | 78.255 |

DINO changes mAP over the established donor64 control by only +.375 / +.224 / +.123 points. Class-bootstrap intervals for that increment are [-.006,.923], [-.203,.689] and [-.371,.649], all containing zero. Its improvement over native semantic is +5.170 / +3.266 / +4.795 points. It does not meet the requested improvement on Ext-2, does not attain approximately 80/77/80, and offers no independent methodological novelty. No encoder is selected separately per benchmark.

The fixed pilot was 79.463/78.085/76.744, versus CLIP donor64 79.160/78.021/76.666. Because all three increments were positive, full confirmation followed the predeclared protocol. The configuration remained unchanged. The complete evaluation uses 14,179 / 12,694 / 2,130 queries and 17,100 / 12,552 / 27,262 gallery images. DINO is used only for gallery neighbors; query semantics and photo word probabilities remain frozen CLIP outputs. Uniform averaging excludes self and uses k=64 throughout.

All native and CLIP-donor AP values replay the previous full evidence within 2.981e-7. Full-query evaluation exactly reproduces the saved pilot AP for every arm. Independent canonical metric checks pass; FP64 explicit neighbor means differ by at most 9.407e-8. Checkpoint hashes, strict loading, parameter fingerprints and batch consistency are verified. Additional encoder pretraining is a real resource change and must be disclosed in comparisons.

[Protocol](INDEPENDENT_PHOTO_MEMORY_PROTOCOL.md) · [full verification](results/independent-photo-memory/full-snapshot/full-verification.json). Pilot archive SHA-256: d578a7aa7a4be42631e9c6e57416fbd157cb9d7bf07d7e6afa59d75766d196a8. Full archive SHA-256: b6cc066a4996fbd0c83649a0c810405bacff48a90f06721c5a68b20dc6c46dca. Large feature and neighbor files remain on Kaggle, with hashes recorded in the verification file. Primary sources: [DINOv2](https://github.com/facebookresearch/dinov2) and [MARC](https://arxiv.org/abs/2609.23409). This adapts an unlabeled semantic memory, not the complete MARC classification system.