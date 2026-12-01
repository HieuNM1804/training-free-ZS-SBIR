# Eligible inductive best: public vocabulary only

Full verified results: **85.278145 / 78.407379 / 81.786446** (Sketchy Ext1 mAP / Sketchy Ext2 mAP@200 / TU-Berlin mAP). These are project-best eligible runs, not a published-SOTA claim. Settings were tuned separately on the supplied unseen benchmarks. This is a strong tuned baseline, not an established methodological contribution.

The standalone entry point is research/public_text_query/build_public_method.py. Its inputs are the unlabeled gallery, public vocabulary and text banks, frozen CLIP encoder, and explicit configuration. Target class names, labels, benchmark identity, other sketches, and query neighbors are absent. The evaluation wrapper chooses a profile in best_settings.json.

Vocabulary starts with 20,558 public Open Images words. Ext1 and TU add 2,087 public first-noun WordNet parents; TU additionally collapses first-sense aliases to the shortest name. No benchmark class list is appended or used to filter words. Vocabulary naturally overlaps target categories without providing their benchmark membership.

The gallery selects public concepts by coverage. Public source synonyms and coarse ancestors are selected using gallery pseudo assignments. Each sketch independently selects text hypotheses and, where configured, one generic attribute per hypothesis. A maximum over target-text evidence ranks photos. No posterior dot-product retrieval, query graph, gallery KNN, training, gradients, image augmentation, or prompt averaging is used.

| Setting | Ext1 | Ext2 | TU |
|---|---:|---:|---:|
| Concepts / candidate pool | 32 / 512 | 32 / 256 | 64 / 2048 |
| Retained hypotheses | 16 | 8 | 16 |
| Generic descriptors | shape | none | parts |
| Source coarsening AP tolerance | 0 | 0.05 | 0.02 |
| Gallery stability slices | 5 | 5 | 1 |

Complete prompts, source correction, photo scale, relation text, tree settings, and vocabulary profile are in best_settings.json. Five slices use public photo assignments with seed 137. This is a stability condition, not held-out validation.

Full datasets: 14,179 / 12,694 / 2,130 queries and 17,100 / 12,552 / 27,262 photos. Metrics follow the existing evaluator, including Ext2 AP@200 normalized by relevant hits retrieved in the first 200.

Release v19 reproduces every AP and precision value exactly. The separate public-lean-index-v19 audit checks all 29,003 queries: every singleton and reversed batch yields identical retrieval scores; empty batches work; a fresh tensor-only process reproduces scores. No construction modules or CLIP checkpoint are needed to score already encoded sketches. Frozen CLIP parameter digest remains 0a3e740da052f17eecc5516b852a053d5debb58d34b2b3ad95015d836c36bfa0.

Evidence: docs/results/public-release-replay-v19/remote-snapshot and docs/results/public-lean-index-v19/remote-snapshot. Archive hashes: e922b0491e7e8bb60827122d98cdb2bc5d102b1ab485d1bc1593653583408a30 and d2f39c0a8e80b4af9087a6631f500cc43b4bbab866af27b4287f355c2f6c0fc3.

The research goal remains active. Oracle diagnostics and known-target-name runs are excluded from this register.
## Mechanistic controls after v19

With identical candidates and acceptance tolerances, closest-ancestor selection gives 85.192482 / 78.228973 / 81.488831; selecting highest gallery discrimination gives 84.831154 / 78.197441 / 81.764702. Coarsest accepted text remains best in this experiment. This supports an abstraction interpretation locally, not a novelty claim. Evidence: public-coarsening-policy, archive 1101768b5ab0c10d31f2329a96e6f93624a07f80cf13b704f39a99d72607f33f.

Post-hoc text potential uses labels only after freezing the index. Best single text selected by an oracle within top two reaches 89.176437 / 85.907906 / 86.159325. This is neither a deployable method nor a mathematical bound on combined-text retrieval. Its role is to locate ambiguity in query-to-text selection. Evidence: public-text-potential-v19, archive 49023a78c1b0e024eedb11ccae530d9f545d6fca4ed6bab7fc18d8af8a4cb1b5.

Joint caption inversion selects the noun and generic descriptor together. Full best results over k=1,2,4,8,16 are 84.161568 / 78.407379 / 78.584030. Ext2 has no descriptors and therefore serves as an identity control at k=8. The experiment rejects generic descriptor maximization as a useful noun disambiguation mechanism here. Evidence: public-joint-caption-v19, archive 934cd6068c05197446ce41e4ba9042f65169ec6435f9b79e99c9da7ea9520727.

Named public WordNet glosses were tested after v19, without target class names. Best full results over three single-sentence forms were 81.150520 / 73.570190 / 81.045097, all below the retained baseline. The code and complete AP arrays are in docs/results/public-named-gloss-v19/remote-snapshot; archive SHA256 50dafe8dcef29830994cd8345eb978a7c46f50d672e04b54fb1b850f288ea5c5. This is a negative low-novelty control, not a contribution.


Empirical source-to-target quantile transport failed on full evaluation: best over five strengths was 51.935535 / 49.400780 / 32.392139. Gallery source-score maxima were exceeded by the native top-one sketch concept on 30.98% / 51.76% / 81.92% of queries. Endpoint clipping and changed concept choices are observed failure symptoms; they do not establish the only cause. Evidence: public-quantile-text-v19 archive 91019cd008989363e305dc51f0fcd9c56122c205323397102d58c55cf0848b52 and public-quantile-diagnostic-v19/bridge-result.json. No quantile method is promoted.
