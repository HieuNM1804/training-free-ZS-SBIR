# Historical method: excluded from final protocol

This mechanism requires unseen class names and is ineligible. CURRENT_PROTOCOL.md is authoritative.

# Current inductive retrieval mechanism

The best completed inductive results are84.681602/76.202370/82.724922 on Ext1/Ext2/TU. These are benchmark-specific settings, not one common configuration and not a published-SOTA claim. They use known unseen class names. The user permits hyperparameter exploration on these benchmarks.

Each original sketch independently selects one text concept. Text prompts are individually encoded by frozen CLIP B/32. The chosen concept determines a text-image ranking of the gallery. No posterior-dot score between sketch and gallery is used. Native CLIP cosine still uses normalized inner products. No image augmentation, prompt averaging, additional model, training, gradients or nearest-neighbor propagation is involved.

Ext1 uses a drawing of a {class}. and a photograph of a {class}. Its query concept logits receive a fixed gallery-derived class bias with solver temperature0.05 and bias strength1.0. TU uses a line drawing of a {class}. with the same photo prompt and solver temperature, strength0.5. The gallery-only bias balances soft concept mass to a uniform prior; no query statistic or true gallery label is supplied. Both rank gallery images by log softmax of100 times the photo-text similarities for the selected query concept.

Ext2 uses a black and white drawing of a {class}. and a photo of a single {class}. No gallery bias is applied. Gallery score is the similarity to the selected text minus the largest similarity to a different class text.

This is inductive in the query and gallery-aware in its offline setup. A new sketch is not inserted into a query pool. No label correction is copied from the previous transductive experiments. The fixed gallery correction may need recomputing if the gallery changes. The uniform prior is a modeling assumption and does not use measured true class frequencies.

The text bottleneck is categorical: two sketches selecting the same concept receive the same gallery ranking. This limitation means that the current result does not establish preservation of within-class drawing detail or arbitrary compositional text understanding. The next experiments should improve this limitation or independently improve text-concept inference without using other queries.

Singleton/batch checks cover64 deterministic queries in each dataset for each gallery-calibration configuration. Scores agree within2e-6 and predicted concepts agree exactly. All query APs are evaluated:14179/12694/2130 queries against17100/12552/27262 gallery photos. Canonical evaluator checks cover represented predicted-concept rankings; full expansion has previously validated the repeated-ranking factorization. Instance labels enter evaluation only.
