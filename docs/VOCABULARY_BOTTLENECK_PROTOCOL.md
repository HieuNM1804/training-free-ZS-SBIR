# Label-assisted vocabulary diagnosis

This is a diagnostic, not a proposed method or a fair improvement over the class-name-free semantic baseline. Target class names supply additional information. No per-image class labels enter vocabulary construction or ranking; labels are used only by the evaluator.

Compare four fixed vocabularies: original 601 nouns; original plus missing target category names; target category names only; original plus an equal count of other public ImageNet names sampled with seed137. Lowercase, underscore and hyphen replacement are the only canonicalization rules; no hand-written aliases. Reuse original prototype columns wherever canonical names already match. Keep both domain templates, scale100, sketch-flip probability averaging and raw-dot retrieval.

For each vocabulary, measure direct retrieval and the same native-RGB donor64 control. The four-by-two design distinguishes vocabulary coverage, removal of distractor names, nonspecific dictionary expansion, and gallery uncertainty. It does not identify a deployable unsupervised category-discovery mechanism. The count used by the random-addition control is itself target-name dependent.

Use the previous 768 query paths for each Sketchy split, seed42 sample768 from TU-Berlin, and all gallery photos. All numerical operations and metrics run on offline Kaggle, with no gradient, training, fitted parameters or model updates. Record the exact word lists, missing names, class-name information boundary, source hashes, parameter hashes, per-query AP and matched baseline. Strong diagnostic performance is evidence about the bottleneck, not novelty or a proof that equivalent label-free inference exists.
