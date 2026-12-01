# Public text query experiment

Inference assets are the fixed public Open Images catalogue with SHA25684a4373a0efb7fd6d93fe19b0e7ceb6c1b855c233d13b9b78a9a33655c9fdce3. The same deterministic ASCII normalization used in the previous public vocabulary control produces20558 words. No benchmark names, class list, target-specific descriptions, or oracle vocabulary additions are supplied to inference.

PublicTextIndex accepts only gallery feature tensors and public drawing/photo text banks. PublicTextQuery accepts only the current query tensor and fixed index. The benchmark wrapper loads labels and split names solely for selecting the established evaluation dataset and computing metrics. It never passes class strings or labels into either inference class. No instance labels construct scores or choose vocabulary entries.

Conditions: fixed601 public reference, entire public catalogue, and gallery-supported public vocabulary sizes64/256/1024/4096. Support is the mean probability of each public word across fixed gallery photographs. This is offline gallery adaptation; no query pool, query statistics, nearest neighbors, image augmentation, learned model parameters or gradient computation are used. The selected vocabulary is shared by all future independent queries. Vocabulary lists and singleton consistency checks are retained.

A sketch chooses one public concept by frozen drawing-text cosine. Its photo ranking uses raw text-image cosine, concept-versus-strongest-rival margin, or log probability across the same fixed public vocabulary. No sketch-photo posterior dot is used. There is no average over prompt encodings. Source and target are one drawing and one photo template per word.

All conditions run full14179/12694/2130 queries and17100/12552/27262 gallery images. Canonical AP checks are performed for one query per128-query batch, while all queries contribute to reported metrics. Both model hashes and text-bank hashes are saved. The narrow singleton check covers64 deterministic queries; report the scope rather than claiming exhaustive floating-point batch invariance.

Known-target-name results from earlier rounds are ineligible after the user's clarification. They remain historical diagnostic evidence and must not populate the public-only best register. Public601 results from earlier runs may serve as matched public controls only after checking that the inference used the unchanged public list without target augmentation. The goal remains active until the user stops it.
