# Independent frozen encoder: diagnostic result

This experiment adds a public frozen DINOv2 ViT-S/14 checkpoint; it is not a same-backbone comparison or a novel method. All model loading, extraction and numerical checks ran on offline Kaggle. Local work downloaded and transferred source and weights only. No gradients, training or fitted parameters were used.

| Sketch to photo class-macro AUROC; 768 sketches and 2,048 photos | Ext-1 | Ext-2 | TU |
|---|---:|---:|---:|
| Frozen DINOv2 ViT-S/14 | .8042 | .7573 | .7247 |
| Frozen CLIP visual, original view | .7920 | .7714 | .8115 |
| CLIP semantic, original view | .9477 | .9515 | .9696 |

DINO improves photo-to-photo discrimination over CLIP visual (.9722/.9666/.9581 versus .9540/.9507/.9554), but remains below semantic (.9843/.9855/.9913). It is substantially weaker for sketch-to-sketch and both cross-domain directions. The paired class-bootstrap intervals for sketch-to-photo DINO minus semantic are entirely negative on all three benchmarks. This does not rule out complementary errors or local-neighborhood benefits; those were not measured by this marginal AUROC diagnosis. No full-gallery extraction or mAP claim follows from these results.

Features use original views, RGB resize 224 bilinear and the respective model normalization. The photo subset uses seed 137 and is identical across representations. The comparison intentionally distinguishes DINO's extra pretraining resources from the original CLIP baseline. Labels construct evaluation pairs only. AUROC counts all positive-negative comparisons for each anchor and averages by query class; it is not retrieval mAP.

Checkpoint SHA-256 matches the official 88,283,115-byte file. Strict state loading passes. Parameter fingerprint is unchanged before and after all extractions: b613086e834c53ef0f982bf072d360fedeb27189192d8e1b833d84c70090b5d2. Repeated features at batch size four versus 128 differ by at most 5.961e-7. Parameters have no gradients. Direct pair enumeration verifies rank AUROC, and all statistics replay exactly from the remote feature files. The compact export contains every per-anchor AUROC, identities and labels; large features remain on Kaggle with hashes in verification.json.

Transfer initially exceeded the bridge's one-MiB job limit. Source and checkpoint were then transferred through 170 bounded jobs, all successful, and reassembled with a matching SHA-256 on Kaggle. A verification attempt in the persistent notebook encountered an unrelated cached analysis module; running the identical bundle in a fresh subprocess succeeded. Neither issue changed inference results or tolerances.

[Protocol](INDEPENDENT_ENCODER_PROTOCOL.md) · [verification](results/independent-encoder/remote-snapshot/verification.json) · [official DINOv2 source](https://github.com/facebookresearch/dinov2). Evidence SHA-256: `02d997f43bf90edc3cfa50c2a9693ba407e87fcccbde7e8ec7e396e0f554c278`. Official source archive SHA-256: `9180e2d88cb94389e66e1f3d55b52977d3dddc84c71463a5c4d47d5851843c18`.