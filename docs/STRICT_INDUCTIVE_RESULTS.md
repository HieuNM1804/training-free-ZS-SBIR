# Latest correction: no photo-to-vocabulary scoring

The user explicitly excludes measuring gallery photos against vocabulary words, even when the computation is independent per photo. This is stronger than ordinary gallery independence. The previous permission for fixed per-photo text comparisons is superseded. Do not construct a photo-text score table, a photo semantic posterior, or a gallery word distribution. Text may inform a sketch-only transformation. Gallery items retain their original frozen image embeddings and are compared only with the resulting query representation. No gallery statistics, no query population statistics, no target class names in inference, no training or gradients. All numerical work stays on offline Kaggle. No augmentation or prompt averaging.

Earlier strict-fixed, strict-shape and other photo-vocabulary methods are excluded from the latest eligible register. Their results remain historical evidence. The old 73.39 / 70.57 / 73.44 maximum is not eligible under this correction. Use the globally class-disjoint seen-development-v2 data for development and freeze a single configuration before full unseen evaluation. Repeated benchmark exposure remains exploratory research and cannot be described as an untouched test.
# Gallery-independent text retrieval

Initial verified primary baseline: **72.484947 / 70.213699 / 71.754440** on full Sketchy Ext1 mAP / Sketchy Ext2 mAP@200 / TU mAP. This is a project reference, not a published-SOTA claim. The requested Ext1 >78 is not achieved.

All numerical work runs on offline Kaggle. The public vocabulary is exactly the 601 lowercased Open Images V7 boxable display names, verified against the official CSV. No target class names enter method construction. Original frozen CLIP ViT-B/32 is used, no gradients or training, no image augmentation, no prompt averaging. Source: `a sketch of a {}.` Target: `a photo of a {}.` Primary k=16, photo scale=100, query prior=1, identical on all three benchmarks. k=1 is a declared ablation, not a replacement selected by benchmark score.

Every photo is independently compared with fixed target text. Log-softmax runs across words within that photo, never across photos. Every sketch selects its own hypotheses from fixed source text. Maximum evidence combines each hypothesis with its photo evidence. No gallery median, vocabulary coverage, pseudo labels, Sinkhorn, coarsening or neighbors are used. Insertion, removal and reorder of gallery candidates preserve scores exactly in checked fixtures; singleton and reversed query batches match exactly. Labels appear only in split loading and metric evaluation.

These benchmarks were heavily exposed in earlier research. New inference has no annotation inputs and fixed settings, but the current program is exploratory development on exposed benchmarks, not an untouched test of generalization.

| Fixed candidate | Ext1 | Ext2 | TU |
|---|---:|---:|---:|
| Public601 primary | 72.484947 | 70.213699 | 71.754440 |
| First-sense synonym max | 70.641335 | 68.784195 | 67.264816 |
| Cross-prompt text balancing | 61.231880 | 59.637089 | 60.522072 |
| Coarse source / child target | 68.783234 | 67.804916 | 65.845383 |
| Local nonnegative sparse decoding | 67.939247 | 67.363197 | 67.692940 |

Sparse decoding is an adaptation inspired by SpLiCE, not a reproduction. A fixed top32 text dictionary is selected independently per query. ADMM solves nonnegative coefficients with relative penalty 0.5 times the largest correlation, rho=1, 512 iterations. CPU inversion of 32x32 matrices is on Kaggle because the installed CUDA inversion kernel failed. An identity-dictionary analytical fixture has zero discrepancy and zero solver residual. No CLIP weight or dictionary update occurs. Actual-query convergence needs further audit before making solver accuracy claims.

All experiments use 14,179 / 12,694 / 2,130 queries and 17,100 / 12,552 / 27,262 photos. Evidence is in docs/results/strict-fixed-public-v1, strict-fixed-alias-v1, strict-text-balance-v2, strict-descendants-v1 and strict-sparse-public-v2. Each includes complete AP arrays, code and hash-verified archives. Historical 82.80 and 85+ results are excluded because their construction depended on gallery statistics.

The strict-expanded-public-v1 experiment is pending: add all direct first-sense WordNet children to both fixed text banks, keep the same scoring and parameters. No benchmark class matching is used to expand vocabulary. The research goal remains active.

Additional fixed, full controls: expanded dictionary 67.995766 / 67.315201 / 68.968185; text-only style subtraction 64.707336 / 57.691109 / 68.317703; text-conditioned rotation 31.338182 / 39.644623 / 29.685799; query-conditional normalization 53.782154 / 54.200047 / 50.158890; fixed WordNet source tree 26.406300 / 26.836651 / 26.149807; monochrome source sentence 71.574196 / 68.575783 / 69.134232. None improves the primary reference. These are separate fixed candidates, not a hyperparameter sweep selected per benchmark.

The post-hoc text-potential diagnosis is excluded from method comparisons. Best single text within the fixed primary top16 could reach 84.308632 / 89.148346 / 84.289238 if labels were used to choose it. This is not a bound on multi-text retrieval and is not deployable. The diagnostic locates ambiguity in source selection. Full diagnostic arrays remain on Kaggle in strict-text-potential-v1; only bridge output is archived locally because the complete archive is 53,820,154 bytes. Hash: b8528872e63f8643d521e513b3b4e014e9c6bcbed9970cc5e4f670a68fc36f95. Do not claim the complete diagnostic archive is locally present.

Best by the user requested Sketchy Ext1 criterion is now the fixed shape-description method: 73.146431 / 69.739624 / 72.210030. All benchmarks use the same 601 words, eight generic shape choices, k16 and fixed scales. It beats the initial baseline on Ext1 and TU but loses on Ext2. No per-benchmark configuration is selected. Still below Ext1 >78.

Public antichain filtering gives 72.281830 / 69.033882 / 66.711266. Fixed white-image source calibration gives 72.657623 / 70.250458 / 71.402275. The white image is synthetic, constant, used only to compute a source-logit offset; queries are not augmented. Tree Wasserstein gives 53.044456 / 57.055420 / 54.065163. Removing photo log-softmax gives 62.733978 / 64.066788 / 56.102242. The shape, antichain and white reference artifacts are preserved under their strict-* folders. No novel contribution is claimed.

Joint noun-and-shape selection gives 72.612854 / 68.575035 / 71.619835, worse than independent noun then shape selection on all benchmarks. Fixed eight shape phrases, no gallery adaptation, full evaluation. Evidence: strict-joint-shape-v1, SHA256 92e71bd67a3e6db50302355b8907976e462af979e6b3419b0d4d05c63b2f9913. The 73.146431 Ext1 reference remains below the requested threshold.


Exact hypothesis evaluation keeps all 601 public concepts instead of truncating to top16. Plain text: 72.852814 / 71.051834 / 72.512741. With the same eight query-selected shape clauses: 73.388832 / 70.574638 / 73.442749. This is the current project best by Sketchy Ext1, with one fixed configuration across benchmarks. It is not uniformly best on Ext2. The maximum evidence computation uses no gallery statistics and has no top-k truncation hyperparameter. Gallery subset/insertion/reorder and query singleton/reorder fixtures match exactly. Full per-query arrays are archived in strict-exact-hypotheses-v1 and strict-shape-exact-v1. Shape replay at top16 also reproduced every AP and precision value exactly. No contribution claim and no untouched-test claim is made. Goal remains active; Ext1 >78 is not achieved.


Protocol audit correction: development v1 excluded target classes only within its own dataset. Cross-dataset inspection found hot-air_balloon, sailboat and church in Sketchy development although they are TU targets, and sword in TU development although it is a Sketchy target. All selections from strict-seen-calibration-v1, strict-seen-language-v1, strict-seen-selected-v1 and downstream seen lexical, relation, transport and wide pilots are development diagnostics only, not evidence of globally class-disjoint selection. A v2 development cache now excludes canonical names and any shared WordNet noun sense from the union of all three benchmark target lists. No numerical weights are trained. Earlier fixed public-method results remain exploratory and are not reclassified as untouched-test results.
