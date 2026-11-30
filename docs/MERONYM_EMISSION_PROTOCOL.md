# Part-whole emission audit

This label-assisted diagnostic asks whether a material fraction of sketch top-word predictions name parts of the actual class object. It is not a retrieval method or a novelty claim. It uses the complete class histograms already archived by categorical-emission-control and the offline WordNet corpus. No image encoding, fitting or parameter updates are needed.

Map each public bank word and benchmark class name to WordNet noun synsets using literal underscore/space normalization. Report first-sense and all-senses results separately; all-senses coverage can include wrong meanings and is not a validated semantic relation. No manual class aliases or dataset-specific fixes. Class names enter only this retrospective diagnostic.

Two fixed relation scopes: direct part meronyms; and part meronyms up to depth two inherited from the class synset and its hypernym ancestors up to depth two. Exclude member and substance meronymy. Do not tune relation depth, sense selection or mapping after seeing results. The inherited scope is a lexical coverage diagnostic, not a proof that every inherited part is visible in a sketch.

For each class, identify bank words whose mapped synsets intersect its part set. Report query and photo top-word fractions, total weighted fractions, class-macro differences and bootstrap intervals over classes. Report mapping failures, relation coverage, the actual matched words and counts. Compare the two domains on identical class identities; do not turn these labels into inference inputs. Missing ontology coverage limits conclusions.

All numerical work runs on offline Kaggle without gradients or training. Verify WordNet part-meronym inverse links, count totals and fraction bounds. Preserve source and input hashes, mappings and per-class results. The result decides whether this particular part-substitution hypothesis has enough measured support for further investigation. It cannot establish that all sketch ambiguity is lexical or that part-whole reasoning is new.

Primary source: https://wordnet.princeton.edu/documentation/wngloss7wn .
