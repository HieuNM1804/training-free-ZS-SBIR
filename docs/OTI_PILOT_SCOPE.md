# OTI proposal rejected: gradients and training strictly prohibited

Status: CLOSED AND REJECTED by the user on 30 November 2026. Gradients and training are strictly prohibited, including optimization of input pseudo-tokens. This proposal was never implemented or executed. The protocol below is retained only as historical evidence and must not be run. No approval request remains pending.

The current repository protocol explicitly prohibits gradients through the model. Optimization-based textual inversion requires that operation even when all CLIP parameters are frozen. The proposed exception is restricted to derivatives with respect to a fresh input pseudo-token for one query. No network parameter, shared prompt, adapter, class prototype or persistent memory would be optimized.

## Scientific question

Does the frozen text encoder supply a useful content constraint beyond the discrete 601-word posterior? Cross the Gap studies a single-feature inversion using cosine reconstruction, without auxiliary vocabulary regularization or a trained mapping network. Its premise differs from the categorical-channel inversion and residual inversion already rejected in this repository. Applying it to sketch-to-photo retrieval remains an empirical question. [Primary source](https://arxiv.org/abs/2502.04263).

## Concrete pilot

- Existing offline Kaggle kernel; one split per T4; same OpenAI ViT-B/32 checkpoint.
- First 256 queries from each seed-42 permutation, complete original gallery, canonical KD metrics. Independent pseudo-token state for every query; no sharing of optimized state or gradients between sketches.
- One 512-dimensional input pseudo-token with a fixed photo prompt, initialized independently from a fixed random seed. Optimize cosine reconstruction to the frozen query feature. Inspect steps 0, 25, 100 and 350; AdamW learning rate 0.02 and weight decay 0.01 are preregistered pilot choices, not claimed optimal settings or an exact replication of every published configuration.
- Compare direct visual retrieval, Semantic Dot, random pseudo-token and inverted-text-to-image retrieval on identical queries. Report original-only and matched two-view controls separately, with per-query AP, precision, reconstruction loss, wall time and peak memory.
- Verify all model parameters are frozen, absent from the optimizer and byte-identical after execution. Only pseudo-token tensors may receive gradients. Measure native manual text-forward agreement before running optimization.
- No GPT regularizer, generated captions, new checkpoint, Internet request, test-class naming or training on benchmark labels. No TU-Berlin evaluation during this pilot.

Stop if the inversion does not improve on Semantic Dot consistently or its practical cost is prohibitive. A successful prior-art control would still require a distinct ZS-SBIR mechanism and further novelty review before becoming a paper method. If the no-gradient rule is retained, do not run this pilot and continue searching within forward-only inference.
