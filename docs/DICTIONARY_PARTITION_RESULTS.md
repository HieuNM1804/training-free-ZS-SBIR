# Fixed dictionary / partition diagnostic

This is a low-novelty diagnostic, not a contribution. The same independently inferred partitions are used in both grouped arms. All computation was performed on offline Kaggle without gradients, training or new weights.

| Pilot 768, complete galleries | Ext-1 | Ext-2 mAP@200 | TU |
|---|---:|---:|---:|
| Original 601 words | 74.054 | 74.645 | 72.019 |
| Public 20,558 words | 75.872 | 74.114 | 72.761 |
| Original words + fixed partitions | 81.366 | 79.907 | 76.257 |
| Public words + fixed partitions | 85.423 | 76.099 | 78.369 |

The public vocabulary changes the grouped results by +4.057 / -3.808 / +2.112 points. Grouping therefore does not reliably resolve lexical competition. The interaction is +2.239 / -3.278 / +1.370 points; all class-bootstrap interaction intervals include zero. The grouped vocabulary gain is also not class-robust: its intervals are [-0.191,10.301], [-12.772,3.674], [-0.617,5.722]. No full-query confirmation is warranted by these mixed results.

Both grouped arms use native 601-word scores only to break equal group scores. This convention is inherited from the frozen partition control; it is not a new scoring rule. Public ungrouped uses its own posterior dot product. This experiment does not alter partition inference with the new dictionary, so it does not assess that separate intervention.

Ext-2 initially failed the strict per-query baseline replay when native posteriors were formed in batches of 512. Restoring the original full-matrix multiplication passed the unchanged tolerance; the failed log is retained. Ext-1 and TU had already passed. Public posterior replay and independent metric comparisons passed on all benchmarks. Group means were compared with explicit FP64 means. These are numerical checks, not evidence of novelty.

[Protocol](DICTIONARY_PARTITION_PROTOCOL.md) and [verified outputs](results/dictionary-partition/remote-snapshot/verification.json). Archive SHA-256: `34981954f97eb56191eb20a54009a68f05194700254eb65c9e2233d8d9aea278`.