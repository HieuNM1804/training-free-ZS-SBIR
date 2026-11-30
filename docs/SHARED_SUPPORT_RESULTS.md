# Shared-support diagnostic: rejected against simple controls

This uses true class groups and reports correspondence accuracy, not retrieval mAP. All numerical work ran on offline Kaggle without training, gradients or fitted parameters. The shared-support construction does not outperform simple observed-count controls at this favorable oracle level.

| Fixed condition | Ext1 row / assignment accuracy | Ext2 row / assignment accuracy | TU row / assignment accuracy |
|---|---:|---:|---:|
| Shared latent support, separate frequencies | 60.0 / 68.0 | 42.9 / 76.2 | 80.0 / 93.3 |
| Common categorical frequency | 100.0 / 100.0 | 81.0 / 100.0 | 93.3 / 100.0 |
| Observed-support Jaccard | 60.0 / 68.0 | 42.9 / 81.0 | 80.0 / 100.0 |
| Count cosine | 100.0 / 100.0 | 95.2 / 100.0 | 90.0 / 100.0 |

The shared-support model gives positive evidence for 25/25, 21/21 and 29/30 true pairs, but this improved absolute acceptance does not produce better relative correspondence. Its global AUROC is 0.9365/0.9413/0.9814, compared with 0.9993/0.9959/0.9794 for count cosine. A slightly higher TU AUROC does not overcome its lower row and assignment accuracy or the failure on both Sketchy splits. No parameter sweep or unlabeled retrieval implementation follows this diagnostic.

The common-frequency result qualifies the earlier emission audit: a model can reject identical distributions in absolute terms while still ranking same-class pairs above alternatives. Its negative merge factors therefore explain failure of a strictly positive merge rule, not inability of the observations to identify corresponding classes. The measured class-conditional domain difference remains valid, but cannot by itself justify a replacement retrieval mechanism.

Integrated support evidence matches exhaustive enumeration of all nonempty supports in the K=4 fixture; empty observations, domain exchange and assignment fixtures pass. Independent rank and pair-count AUROC agree exactly. Balanced input counts replay the archived prompt-factorial counts. [Protocol](SHARED_SUPPORT_PROTOCOL.md) · [Verification](results/shared-support/remote-snapshot/verification.json). Archive SHA-256: `e88c1152dafb64d456dca31634dafdce1f382269713e95bcc4148ea410013a48`. Sources, counts, all score matrices and assignments are preserved. This low-novelty construction is not selected as a method.
