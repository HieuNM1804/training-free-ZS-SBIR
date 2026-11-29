# Partial FreeCP redundancy adaptation: low novelty

Implement only the redundancy-consistency idea from FreeCP, ICCV 2025, using the frozen CLIP patch features and native attention affinities. No LLM, detailed class descriptions, contour bounding masks, gradient, training or query memory. This is not the full FreeCP method or a claim of novel contribution.

Dense maps use a final-block value-output readout with the patch MLP, following the released MaskCLIP-style branch. Patch affinities average the preceding blocks, undergo three row/column normalizations, symmetrization and squaring. Each concept map is compared with its propagated map. Match the released score denominator, sum of masses, rather than calling it mathematical IoU. Omit bounding-box masks and ambiguity purification. These are material deviations from the paper.

Thresholds are 0.01, 0.03 and 0.1 on all 601 approved nouns. Compare spatial selection with the same number of highest native logits and with a fixed spatial permutation. If a view retains no concept, use the unmodified native posterior and report its frequency. No labels select words or masks. Evaluate the seed-42 768-query pilots against full galleries using canonical KD metrics, FP32 with TF32 disabled, independent original and reflected views. Verify native agreement and parameter hash identity.

Stop development if no shared threshold improves both splits and beats the count control. Even a positive result remains low-novelty prior-art adaptation requiring additional scientific development.

Primary sources: [FreeCP paper](https://arxiv.org/abs/2508.00557), [released implementation](https://github.com/chenqi1126/FreeCP). All inference and numerical verification run in the existing offline Kaggle session.
