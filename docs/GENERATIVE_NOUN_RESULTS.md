# Generative noun likelihood: inconsistent improvement

This is a low-novelty diagnostic, not a new method. Florence-2 evaluates all 601 original public concepts under a common prefix; no gradient, training, fitted parameter or decoder update is used. All numerical work ran on offline Kaggle.

| Fixed 128 queries; complete galleries | Ext-1 | Ext-2 mAP@200 | TU |
|---|---:|---:|---:|
| Semantic baseline | 72.878 | 71.676 | 74.149 |
| Greedy caption semantic | 72.401 | 65.427 | 70.143 |
| Noun likelihood semantic | 74.496 | 66.676 | 71.116 |
| Noun likelihood visual readout | 64.417 | 66.308 | 58.540 |
| Blank-conditioned semantic | 74.912 | 69.188 | 66.820 |
| Blank-conditioned visual readout | 58.734 | 63.640 | 49.308 |

Retaining alternatives before greedy decoding improves over the caption semantic control by 2.095 / 1.249 / .973 points, but does not beat the baseline consistently. The blank-conditioned control was added after seeing the original Ext-2 failure and is explicitly post-hoc. It changes the original noun result by +.416 / +2.513 / -4.296 points. Neither condition warrants full-query confirmation or a novelty claim. No dataset-specific selection is made.

This is exact autoregressive sequence scoring of nouns and EOS given a fixed prefix. The shared prefix probabilities cancel after normalization over the 601 hypotheses. Cached encoder logits match ordinary full-model logits within 1.932e-5; sequential and batched candidate scores differ by at most 3.815e-6. Prefix cancellation changes normalized probabilities by at most 1.014e-6. These numerical checks validate the implementation, not the scientific hypothesis.

Baseline and preceding caption AP replay exactly. Independent metric checks pass, candidate sequences and BOS/EOS boundaries match, and the blank-conditioned posterior replays within the original tolerance. Parameters are unchanged throughout. All log likelihoods, posteriors, captions, candidate tokens, per-query metrics and logs are preserved. The additional pretrained model and uncertain benchmark overlap remain resource limitations.

[Main protocol](GENERATIVE_NOUN_PROTOCOL.md) · [Post-hoc calibration protocol](GENERATIVE_NOUN_CALIBRATION_PROTOCOL.md) · [Verification](results/generative-noun/remote-snapshot/verification.json) · [Calibration verification](results/generative-noun/remote-snapshot/calibration-verification.json). Combined archive SHA-256: `0d7a39a39576019d35068b5483fc5c8bfb0a686c35fe905b76d907d7e0948609`.
