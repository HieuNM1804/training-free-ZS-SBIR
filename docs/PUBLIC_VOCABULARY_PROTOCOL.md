# Public vocabulary expansion control

Low novelty; no proposed contribution. Test whether the target-name diagnostic survives replacing target-specific vocabulary with the fixed public Open Images V7 catalogue already archived in the project. CSV SHA-256: `84a4373a0efb7fd6d93fe19b0e7ceb6c1b855c233d13b9b78a9a33655c9fdce3`.

Read DisplayName with NFKC normalization and casefold, remove empty entries, deduplicate and sort. Retain only ASCII terms supported by the restored tokenizer, recording every excluded term. Do not consult benchmark class names to select terms. Compare original601, public catalogue only, and their union; preserve original prototype columns for exact matches. The original drawing/photo templates, scale100, flip averaging and raw-dot score are unchanged. Each vocabulary is evaluated directly and with the previously frozen donor64 graph. No prior fitting, gradient, training, graph search or score mixture.

Same 768 query paths as the preceding vocabulary diagnosis, all gallery photos, three benchmarks. Encode public text once per domain using the two T4s. Pilot verification recomputes AP from ranks independently. Query labels enter evaluation only. After scoring, target-name coverage may be reported solely as an explanatory diagnostic.

The earlier shared-concept-likelihood branch used 20,931 public words with two prompt templates and fitted mixture priors. This control isolates dictionary expansion under the current single-template baseline and the explicit ban on training. Reproducing a public dictionary baseline is not itself novel, even if it raises mAP. If successful, it identifies a stronger baseline and tests the vocabulary bottleneck; a separate scientific mechanism is still required.
