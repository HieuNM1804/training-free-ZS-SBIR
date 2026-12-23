# Query-selected vocabulary pilot

User-requested experiment, 1 December 2026. The general research goal remains paused; this is a specifically authorized finite experiment.

Use the existing fixed public Open Images catalogue (approximately 20k unique English terms), without adding benchmark names. Frozen CLIP ViT-B/32, offline Kaggle only; no gradients, training, auxiliary model or donor64. Rebuild text and image caches after runtime reset. Reuse the established 768-query subset per split and full gallery. Same original/flip sketch views, prompts, temperature 0.01 and canonical benchmark metrics as the baseline.

Five prespecified sizes: 16, 64, 256, 1024, 4096. Query selection uses the mean of the two full-vocabulary softmax posteriors. For its selected vocabulary, renormalize each query view and each photo separately, average the query posteriors, then dot product. Word identities are shared between query and gallery. No query or gallery instance labels enter selection or scoring.

Compare 601 baseline and full public vocabulary on exactly the same subset. Report per-query AP, class-name top-k coverage, canonical evaluator checks, and scoring time with cached photo logits. Timing excludes image/text encoding, full-vocabulary query selection and ranking; it is not end-to-end latency. The full-vocabulary baseline is batch-computed while top-k is initially per query, so timing is not an optimized fair throughput comparison.

Top-k vocabulary selection is a low-novelty control, not an asserted new research method. Do not compare the pilot values directly with previously reported full-query 84.404/77.509/82.268.

User amendment: run original-only and original-plus-horizontal-flip for ALL seven vocabulary conditions, with independent top-k selection per mode. Photo views remain original only. Current runtime lacks the original ViT-B/32 checkpoint; the attached DFN ViT-H/14 is not a matched replacement. No retrieval result has been produced in this session.

Superseding user correction: FULL queries and FULL gallery, all 42 conditions. Stop the subset workers and retain partial outputs separately; new results go to query-vocabulary-topk-full. Full query counts 14179/12694/2130. Public vocabulary is exactly 20558 terms. Checkpoint now attached and caches restored with exact baseline parameter hash.
