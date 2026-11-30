# Empirical channels are not ordered by simple stochastic garbling

This label-assisted audit evaluates top-word histograms, not retrieval performance. All arithmetic ran on offline Kaggle without training, gradients or channel fitting. Let delta be TV between two sketch classes minus TV between the corresponding photo classes. A common stochastic photo-to-sketch channel requires every delta to be nonpositive; the reverse channel requires nonnegative deltas. These are necessary, not sufficient, conditions.

| Prompt banks | Split | Class pairs | Positive in all four half comparisons | Negative in all four |
|---|---|---:|---:|---:|
| Drawing/photo | Ext1 | 300 | 12 | 225 |
| Drawing/photo | Ext2 | 210 | 7 | 144 |
| Drawing/photo | TU | 435 | 1 | 43 |
| Drawing/drawing | Ext1 | 300 | 10 | 226 |
| Drawing/drawing | Ext2 | 210 | 9 | 146 |
| Drawing/drawing | TU | 435 | 2 | 39 |

The same-bank comparison also violates both empirical orderings. Its largest minimum positive/reverse margins across the four half comparisons are 0.0158/0.1972, 0.0481/0.2968 and 0.2286/0.1786. Some positive violations are small, especially Ext1, and their signs may reflect sampling fluctuations. The TU mug/cup pair has positive margins in both prompt configurations; its repeated comparisons still share samples and are not independent replications.

These results reject exact stochastic garbling of the displayed empirical histograms. They do not establish a population impossibility theorem, confidence bounds on the true total variation distances, or a statement about original images or the full CLIP representation. The unbalanced full-data results differ substantially on TU, demonstrating the importance of sample size. No retrieval method or new scoring rule is inferred from these observations.

Total variation agrees with one-minus-overlap within 2.23e-16. A stochastic-kernel fixture satisfies contraction, and a three-class fixture verifies violations in both directions. All matrices, examples and input hashes are retained. [Protocol](SEMANTIC_GARBLING_PROTOCOL.md) · [Verification](results/semantic-garbling/remote-snapshot/verification.json). Archive SHA-256: `fdb317fd2677775fa29768ed0fb9a6d94b23069fae6c52c7b1c4574c895d14d0`.
