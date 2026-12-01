# Text-mediated retrieval baseline study

All trials use full query/full gallery, original-only images, frozen original CLIP ViT-B/32, existing601 words, no gradients/training, no additional model, donor or image augmentation. The stored legacy flip cache slot is a duplicate original and is never used. Baseline is9ef1fc8,74.58737/71.58935/72.74152.

Stage1: dot, Hellinger affinity, posterior cosine, query log likelihood, symmetric cross log score, cosine of text barycenters, gallery-prior-corrected matching. All six alternatives failed on all three splits.

Stage2: three neutral prompts, three drawing prompts, three photo prompts; compare probability marginalization, geometric consensus, shared semantic templates, and averaged Hellinger evidence across neutral/domain contexts. TU improves but no shared setting has yet beaten baseline across all three splits. Averaging Hellinger similarities across contexts is not multiplicative independent evidence.

Stage3: hard concept decisions, eight asymmetric scale pairs and query top1/4/16/64 with global gallery probabilities. Scale50/100 improves Ext2 but harms TU; therefore follow up with a fixed factorial crossing domain/neutral/shared-drawing prompt consensus and query scales25/50/75/100, photo scale100. Scale calibration alone is low novelty; these are baseline trials, not asserted contributions.

Each trial replays dot against saved full original-only AP within2e-6. All query APs are computed, with independent canonical evaluator checks on one query per batch. Instance labels are only used for evaluation. Hyperparameter selection on the provided benchmark is authorized; resulting gains are exploratory, not independent held-out generalization evidence.
