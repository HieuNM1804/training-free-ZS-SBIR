# Concept sufficiency restoration: a falsifiable mechanism screen

Status: one candidate hypothesis, no novelty claim. Gradient and training are strictly prohibited. All numerical work runs in the existing offline Kaggle kernel with frozen OpenAI ViT-B/32. The preceding goal turn made progress through recorded controls; no live experiment is inherited.

Question: can a small concept-associated circuit carry sketch content into a neutral visual context, rather than merely being necessary to preserve the original prediction? Existing concept ablation and CLS interchange did not establish this. Successful restoration would be a prerequisite for further development, not proof of causal identification or a paper contribution.

Fix block 9, 32 MLP neurons per public concept, and 16 native candidate concepts. Select neurons with the same weight-derived second-order approximation used in concept-causal-dependence. Do not fit weights, use benchmark class names, add data, or change the dictionary.

Let h(x) denote the block-9 residual state and a(x) its post-activation MLP neurons. For a constant white image b, restore only patch-token messages in circuit C: h_restored = h(b) + W_out M_C [a(x)-a(b)]. Keep the CLS row equal to h(b). Run the original final two blocks and read the change in cosine with the candidate text. This is the only proposed score, with fixed logit scale 100 and the unchanged gallery posterior. It is not blended with native scores; native scores only nominate the 16 concepts.

Controls: use the same operation with a gray reference; replace the circuit by a fixed permutation of concept identities; average patch activation differences spatially before restoration; measure the reverse intervention h(x)-W_out M_C[a(x)-a(b)] as a matched necessity score; retain native top-16 logits without intervention. A neutral image is an operational reference, not a literal semantic absence or an in-distribution causal counterfactual. Nonlinear tail interactions and polysemantic neurons may invalidate the interpretation.

Checks before scoring: unmodified tail replay agrees with native forward; no-message restoration equals reference output; the reference self-difference is zero; model hashes remain identical and no parameter has gradients. Use FP32 with TF32 disabled. Seed 42 selects the established 768-query pilots, full galleries, canonical KD metric and mean original/reflected posteriors. Labels enter only evaluation. One split per T4. No TU evaluation.

Advance only if the same restoration configuration gains at least two pilot mAP points on both splits, exceeds native top-16 and matched necessity, and retains its direction under the gray reference. This screening gate is not completion: the requested final improvement remains 4–5 points on full benchmarks with independent novelty. Otherwise archive the failure and do not tune layers, add fusion or expand the mask search.

Prior art: [Second-order lens](https://arxiv.org/abs/2406.04341), [Causal Abstractions](https://proceedings.neurips.cc/paper_files/paper/2021/hash/4f5c422f4d49a5a807eda27434231040-Abstract.html), [Activation patching interpretation](https://arxiv.org/abs/2404.15255). This experiment differs from full-state interchange and deletion only in the intervention tested; that difference does not establish novelty.
