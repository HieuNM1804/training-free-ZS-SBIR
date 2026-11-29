# Uncertainty prior-art scope audit

Inspected on 30 November 2026. No experiment from this audit was executed. This is a compatibility and contribution-boundary review, not evidence that uncertainty methods cannot improve retrieval.

## Over the Top-1, UAI 2025

The official evaluation code sets attention dropout to 0.2 in both encoders and uses 50 stochastic passes. Its confidence output is evaluated through selective removal and calibration groups. The source also includes multiple-checkpoint ensembles. Adversarial confidence implementations call backward or autograd, including the linearized variant. Those gradient paths are excluded by the user's absolute prohibition. Extra-checkpoint ensembles are outside the current approved resource scope. Forward-only dropout remains technically permissible, but calibration gains alone do not establish increased SBIR mAP.

Sources inspected: [paper page](https://proceedings.mlr.press/v286/gomez25a.html), [official evaluation](https://github.com/lluisgomez/uCLIP/blob/main/eval_mscoco.py), [confidence implementations](https://github.com/lluisgomez/uCLIP/blob/main/confidence.py). The PDF fetch through the web tool failed with an unsupported content type; implementation observations here come from the official source, not a claimed reading of that PDF.

## Ranking invariance

A confidence value that is constant across gallery candidates for one query cannot change that query's ordering. Multiplying all scores by a positive query-specific scalar or adding a common query-specific offset leaves AP unchanged, apart from finite-precision ties. Rejecting difficult queries changes the evaluation population, not the original full-query mAP. This elementary observation does not cover posterior averaging, candidate-dependent correction or a new algorithm that changes rankings; those require separate tests and novelty analysis.

## Geometry context

[The Double-Ellipsoid Geometry of CLIP, ICML 2025](https://proceedings.mlr.press/v267/levi25b.html) connects embedding geometry with concept frequency and uncertainty. Its abstract does not establish that removing the modality gap improves ZS-SBIR, or that a new whitening transform would satisfy the present novelty requirement. The project already contains projector and geometry controls. No new geometry modification was launched from this abstract alone.

## Decision

Do not claim a new method based on query confidence, rejection curves or source cosine. The latest discrete search shows source fit can improve while individual target AP falls; the restoration experiment shows concept-specific ablation effects do not establish useful sufficiency. Neither result proves an information-theoretic limit of frozen CLIP. A next candidate must specify how new query-dependent evidence changes the relevant photo ranking and how its causal or probabilistic assumptions can be falsified. The original contribution and 4–5 point full-benchmark target remain unmet.
