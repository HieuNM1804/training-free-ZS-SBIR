# Original-only semantic baseline

Explicit user request, 1 December 2026: run baseline without augmentation on the newly connected offline Kaggle runtime. Full query and full gallery for Sketchy Ext1, Sketchy Ext2 and TU-Berlin. This supersedes the current runtime's top-k work; this branch does not claim completed top-k results.

Frozen OpenAI CLIP ViT-B/32. Original images only for sketches and photos, standard existing preprocessing. Exactly the existing 601 vocabulary entries and prompts `a drawing of a {}.` / `a photo of the {}.`. Softmax scale 100. Raw dot product of the sketch and photo semantic probability vectors. No horizontal flip, additional vocabulary, donor64, diffusion, or reranking. No training or gradients.

Fresh image caches are encoded only once per original image. To retain compatibility with the existing three-element cache schema, the legacy third (flip) slot temporarily duplicates the original features. It IS NOT a flipped encoding. Evaluation explicitly uses `q[:,0,:]` only. These caches must not be reused as real original-plus-flip caches in future experiments.

All queries contribute to AP and precision. Retrieval ranking and metric accumulation use batches of128. An independent canonical evaluator checks the first query of every batch; that verification subset does not reduce the retrieval evaluation set. Ext1/TU use full-gallery AP and precision@100; Ext2 uses AP@200 (retrieved positives denominator) and precision@200.

Expected counts:14179/17100 (Ext1),12694/12552 (Ext2),2130/27262 (TU), queries/gallery. Model hash before and after each cache encoder must match the established baseline hash. Numerical work runs on Kaggle only. Source and evidence are exported locally.
