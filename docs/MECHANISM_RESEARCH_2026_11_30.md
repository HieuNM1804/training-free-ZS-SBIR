# Mechanism audit, 30 November 2026

The contribution objective is still open. No result in this checkpoint establishes a new method or a 4–5 point improvement. The user explicitly excludes edge and contour methods. The contour-occupancy branch is retired as a negative control.

## Execution and protocol

All numerical work runs in the existing offline Kaggle kernel, with one Sketchy split on each of two Tesla T4 GPUs. The local workspace edits source, transports jobs and stores verified artifacts. CLIP is frozen OpenAI ViT-B/32; no gradients, new checkpoints, models or datasets are used. The queue is `.colab_bridge/jobs`; `Submit-KaggleJob.ps1` and `Read-KaggleJob.ps1` in the workspace `.review` directory operate the existing notebook kernel. Source manifests and SHA-256 checks accompany artifacts.

Retrieval pilots use 768 queries selected by seed 42 and the complete gallery: 17,100 and 12,552 images. Baseline mAP is 76.4591 and 71.6336 on these particular samples, not the full unseen benchmarks. Query probabilities average original and horizontally flipped views. The canonical KD evaluator receives a ranking-preserving unit-vector construction because it otherwise applies cosine normalization. Ext-1 uses mAP@all/P@100; Ext-2 uses mAP@200/P@200. Labels enter evaluation only. No TU-Berlin evaluation has occurred in this session.

## Completed internal interventions

| Experiment | Ext-1 delta mAP | Ext-2 delta mAP | Interpretation |
|---|---:|---:|---|
| Replace CLS broadcasts to patches by blank-image values, blocks 8–11 | -0.80 | -1.28 | Broadly removing feedback is unsupported |
| Shared noun states across domain prompts, starting block 0 | +0.31 | -0.28 | No consistent retrieval benefit |
| Remove block 9 MLP contribution to patch residuals | -47.53 | -48.70 | Strong necessity, not evidence of sufficiency or novelty |

The final-block patch intervention leaves the CLS embedding exactly unchanged. Self-patching noun states is also exactly an identity. Native eager and cached encodings differ slightly through floating-point execution; native replay controls are retained.

The register prerequisite audit uses 512 images and 512 sketches per split. No observed sample at any of 12 blocks has a maximum-to-median patch-norm ratio above three. This weakens the specific large-norm-outlier rationale on this checkpoint; it does not prove all register interventions ineffective.

## Current diagnostic

Reproduce the aggregate second-order MLP pathway from Gandelsman et al., then compare query-only and both-domain readouts. This is explicitly a prior-art control. The next decision requires measured retrieval usefulness and an independent mechanism addressing sketch abstraction; renaming the lens as a retrieval method would not establish novelty.

Source: [Interpreting the Second-Order Effects of Neurons in CLIP](https://arxiv.org/abs/2406.04341). Related prerequisite: [Vision Transformers Don't Need Trained Registers](https://arxiv.org/abs/2506.08010).
