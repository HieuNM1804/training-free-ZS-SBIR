# TCA token condensation for SBIR: low novelty

This experiment isolates the forward-only token condensation module of TCA, ICCV 2025. It is an adapted prior-art control, not the requested new contribution. Gradients, training, input-token optimization, online query memories and test-class text prompts are prohibited.

The official implementation selects tokens at blocks 3, 6 and 9. CLS attention ranks patches. The high-ranked subset passes through directly; an intermediate subset is represented by four greedy centers with inverse-distance averaging; low-ranked tokens contribute one attention-weighted aggregate. An EViT control preserves the selected subset without the four-center representation. A score-permutation control rotates patch selection scores while retaining the same condensation counts.

Adaptations: no CLS cache from preceding queries, no TDA logit cache, unchanged 601-word Semantic Dot retrieval and unchanged gallery features. The first greedy center is fixed at index zero rather than sampled globally, making each query independent of batch order. Computation of centers and distances is float32. The model uses OpenAI ViT-B/32 rather than assuming identical published checkpoint behavior. Thus the experiment does not reproduce the complete TCA pipeline or claim its published performance.

Run native replay and each control at drop rates 0.1 and 0.2, on the established seed-42 768-query sample per Sketchy split and the full gallery. All calculations run on Kaggle offline, one split on each T4. Compare against the cached Semantic Dot probabilities and original KD metrics. No TU-Berlin evaluation is planned unless one shared configuration improves both Sketchy splits and survives its controls.

Check native forward agreement and SHA-256 parameter identity before and after inference; require all parameters frozen with no gradients. Store token counts, AP and precision per query, and source/tensor checksums. A pilot gain alone does not demonstrate generalization because these queries have been repeatedly inspected in this project. Do not expand a failing pilot into an unconstrained layer/rate search.

Primary source: [TCA official repository](https://github.com/Jo-wang/TCA), especially clip/model.py and clip/utils.py, inspected on 30 November 2026. The previous goal turn made progress by implementing and validating WaffleCLIP-SBIR on full benchmarks. This turn inherits no running experiment; a fresh Kaggle probe confirmed only the notebook kernel was using GPU memory before the new launch.
