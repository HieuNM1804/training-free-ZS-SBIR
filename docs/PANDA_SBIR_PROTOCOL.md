# Panda negative augmentation: prior-art SBIR control

Low novelty, not a new contribution. Source: Deng et al., Panda: Test-Time Adaptation with Negative Data Augmentation, AAAI2026. Released repository revision9f02da28f42e4f6e8fa65e8aeba9aa760cafe88d. Use only the frozen CLIP path, not the trainable adapters in the repository.

The released operator groups a batch into32-pixel patches. Each of ceil(B/10) negative images combines same-location patches drawn independently from images other than a sampled base image. CLIP encodes these composites; their normalized feature mean contributes a subtractive logit offset with beta0.6. The corrected feature is not renormalized. These are the released CLIP defaults, not tuned SBIR parameters.

Use the established768 pilot queries per split, complete original galleries and601-word semantic banks. Each batch contains32 queries with original and flipped views, giving64 inputs and7 negative composites. Fixed seed42 plus batch index. Thus the control is transductive within each fixed query batch. Preserve the selected query order. Average corrected view probabilities at scale100, then use the original semantic retrieval score. Gallery representations remain unchanged.

Conditions: cached baseline; native forward; Panda composite offset; mean-original-batch offset; white-canvas offset. Every offset uses beta0.6 and the identical readout. Mean-original and white controls test whether composite construction contributes beyond a generic mean shift. No additional fusion, normalization, memory, patch-size sweep, beta sweep or benchmark-specific selection.

All image processing, inference and numerical verification run on offline Kaggle without gradients, training or weight updates. Use the actual author shuffle function. Verify patch provenance on an indexed synthetic batch, output cardinality, same-location preservation and exclusion of each sampled base. Batch size must exceed one, since the released rejection sampler cannot terminate for a singleton batch. Verify the original forward, unchanged parameter hashes, exact cached baseline AP and independent retrieval metrics. Export per-query AP, offsets and source hashes. A gain would remain a prior-art transfer requiring an independent novelty argument; a failure applies only to this protocol.

Primary sources: https://github.com/ruxideng/Panda and https://ojs.aaai.org/index.php/AAAI/article/download/37353/41315 .
