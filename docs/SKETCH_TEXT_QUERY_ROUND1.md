# Round1: single-sentence text inversion

All conditions use full queries and gallery, original images only and frozen CLIP B/32. Query text is inferred from the sketch. No image proxies, learned tokens, gradients, extra models or prompt averaging.

| Condition | Ext1 | Ext2 AP@200 | TU |
|---|---:|---:|---:|
| Original601 semantic baseline |74.58737|71.58935|72.74152|
| Raw visual cosine |30.16070|36.17636|29.08634|
| Public601 one-word sentence |56.73904|59.36687|55.08467|
| Public601 two-word sentence |60.94140|63.09356|58.00045|
| Public601 four-word sentence |60.47190|63.22057|56.80241|
| Augmented two-word sentence |66.37923|65.30347|63.79809|
| Closed target-name one-word sentence |77.72714|74.02805|72.35085|
| Closed two-word sentence |53.48355|53.62747|50.32871|
| Closed four-word sentence |42.15387|45.26503|34.45832|

The inferred single target name gives improvements on both Sketchy splits versus601 semantic baseline, but slightly loses on TU. Matched closed semantic controls84.72178/74.70941/82.75807 remain stronger. Combining multiple competing class names into one sentence is especially harmful in the closed vocabulary. These are observed outcomes, not proof that CLIP cannot compose attribute descriptions. The next experiment explicitly distinguishes descriptive attributes from lists of competing nouns.

The retrieval endpoint is native normalized text-image cosine. This differs from old semantic-posterior dot but still mathematically uses an inner product in CLIP space, as disclosed to the user. Names are inferred, not taken from per-instance labels. Closed and augmented conditions use the authorized unordered unseen class names.

Full per-query AP, actual query sentences, metadata, source and logs are archived in results/sketch-text-query. SHA25624c9cfade4d12facd1c43ea4b69cae3a94e5db8d4e30c502e7aedf1c13ad75ce. The original baseline AP replay is exact. Re-encoded semantic controls differ by less than0.0002 mean AP points due to text-encoding batch shape. Full metrics use every query; canonical independent checks inspect the first query of each128-query batch. No claim is made that canonical checks cover all queries.

The active goal is not complete. The user will decide when to stop; reporting this full round does not end ongoing experiments.
