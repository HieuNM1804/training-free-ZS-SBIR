# Radial abstraction diagnostic

Use the zero-shot Radial Embedding geometry of Alper and Averbuch-Elor, ECCV2024, without its optional fine-tuning. This is a prior-art diagnostic, not a proposed method. Root r is the normalized CLIP text embedding of the empty string. Genericness is distance to r; entailment from general a to specific b is ordered by cosine(a-r,b-a), avoiding an unnecessary arccos.

Test every available Sketchy sketch against its actual source photo, identified by filename suffix removal. Do not use TU for source-pair claims because its sketches are not paired this way. Use the normalized original sketch feature; report flip separately as a replication. Compare source pairs with a seeded different-source photo in the same category and a seeded different-category photo. Category labels only form diagnostic controls. Do not infer category retrieval quality from source-pair accuracy.

Controls: root at zero and root from the text 'a photo of an object.'; native image cosine. Report how often sketches are closer to the root than source photos, matched source-versus-control win rates for entailment and cosine, and category-macro means. Fixed seed137. A geometry that merely detects depiction style, rather than source or category relation, does not establish abstraction useful for SBIR.

All encoding and numerical work run on offline Kaggle, no gradient/training or parameter updates. Verify empty-string tokenization is exactly start/end tokens with padding; hash parameters before/after. Check the algebraic angle calculation against direct vector normalization. Archive per-pair values and identities for reproducibility.
