# WaffleCLIP adapted to SBIR: low novelty, needs further development

The user explicitly prohibits gradients and training. The OTI proposal is closed; no gradient exception is pending. This experiment uses inference_mode throughout and freezes every parameter. It is a prior-art baseline, not the requested novel paper method.

Source: [WaffleCLIP, ICCV 2023](https://github.com/ExplainableML/WaffleCLIP), particularly waffle_tools.py and base_main.py. The method averages cosine scores from shared random word and character descriptors. That average is computed exactly by averaging individually normalized text features without normalizing their mean. A normalized-mean variant is reported separately because it is not algebraically the same default.

SBIR adaptations: replace benchmark class names with the approved 601 Open Images nouns; use the existing drawing and photo prefixes; derive random words and character alphabets from those public nouns rather than the upstream word_list.pkl and GPT descriptor files. Use 15 word and 15 character descriptors shared across all nouns and both domains. Use seed 42. No new corpus, LLM, gradient, optimizer, learned prompt, model or caption is involved. The random descriptor distribution therefore differs from the original implementation; results are not an exact paper reproduction.

Independent text bank construction runs once per domain on two T4 GPUs in the offline Kaggle kernel. Cached image embeddings remain fixed. The primary configuration is the unnormalized 30-descriptor mean on both sides. Controls are plain prompts, words only, characters only, normalized mean, and changing only the query or gallery bank. They diagnose the adaptation; none counts as a separate novel mechanism.

Start with the established 768-query seed-42 pilots, complete galleries, and original KD metrics. Use the average of per-view probabilities for sketch and raw posterior dot products for ranking. The rank-preserving evaluator wrapper avoids unwanted cosine normalization of posterior vectors. Query class labels are used only for metric computation. No benchmark class list selects descriptors or modifies text banks.

If a shared configuration improves both pilots, run the complete two Sketchy splits and report paired effects. Select by equally weighted mean mAP, then mean precision. No TU evaluation before a configuration and checksum are locked. Repeated use of the pilots must be disclosed. A useful score remains low-novelty prior art and requires a different scientific contribution before promotion to the main method.

While the text bank jobs run, implement and verify evaluation and provenance scripts locally. Only remote GPU jobs execute numerical experiments. Local actions are code edits, source inspection, file transport and evidence storage. Do not publish or push.
