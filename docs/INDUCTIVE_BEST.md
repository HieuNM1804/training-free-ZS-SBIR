# Latest correction: no photo-to-vocabulary scoring

The user explicitly excludes measuring gallery photos against vocabulary words, even when the computation is independent per photo. This is stronger than ordinary gallery independence. The previous permission for fixed per-photo text comparisons is superseded. Do not construct a photo-text score table, a photo semantic posterior, or a gallery word distribution. Text may inform a sketch-only transformation. Gallery items retain their original frozen image embeddings and are compared only with the resulting query representation. No gallery statistics, no query population statistics, no target class names in inference, no training or gradients. All numerical work stays on offline Kaggle. No augmentation or prompt averaging.

Earlier strict-fixed, strict-shape and other photo-vocabulary methods are excluded from the latest eligible register. Their results remain historical evidence. The old 73.39 / 70.57 / 73.44 maximum is not eligible under this correction. Use the globally class-disjoint seen-development-v2 data for development and freeze a single configuration before full unseen evaluation. Repeated benchmark exposure remains exploratory research and cannot be described as an untouched test.
# Protocol superseded: strict gallery-independent results

The current user requirement excludes gallery-dependent vocabulary construction, calibration, pseudo labels, coarsening, and neighbors. Historical scores below, including 82.80 and v23, are not eligible under this requirement. They remain archived for analysis only. The previously inspected fixed-wide, zero-bias numbers were chosen from benchmark sweeps and must not be advertised as untouched zero-shot test performance.

A new fixed-public601 run is preregistered on offline Kaggle at strict-fixed-public-v1: one source sentence per word, one target sentence per word, k=16, fixed scales 100 and 1, no aggregate gallery statistics, no target annotations during method construction. The k=1 configuration is a declared ablation, not a replacement selected from unseen scores. All three benchmarks use identical settings. Gallery insertion, subset and reordering checks must preserve pair scores. Every query must score independently. Numerical results are pending; the earlier experiments exposed these benchmarks, so all current research is exploratory even when the new construction receives no annotations.

The original lower sections are historical records and do not override this protocol.
# Eligible inductive best: public vocabulary only

Full verified results: **85.327927 / 79.063591 / 81.816277** (Sketchy Ext1 mAP / Sketchy Ext2 mAP@200 / TU-Berlin mAP). These are project-best eligible runs, not a published-SOTA claim. Settings were tuned separately on the supplied unseen benchmarks. This is a strong tuned baseline, not an established methodological contribution.

The standalone entry point is research/public_text_query/build_public_method.py. Its inputs are the unlabeled gallery, public vocabulary and text banks, frozen CLIP encoder, and explicit configuration. Target class names, labels, benchmark identity, other sketches, and query neighbors are absent. The evaluation wrapper chooses a profile in best_settings.json.

Vocabulary starts with 20,558 public Open Images words. Ext1 and TU add 2,087 public first-noun WordNet parents; TU additionally collapses first-sense aliases to the shortest name. No benchmark class list is appended or used to filter words. Vocabulary naturally overlaps target categories without providing their benchmark membership.

The gallery selects public concepts by coverage. Public source synonyms and coarse ancestors are selected using gallery pseudo assignments. Each sketch independently selects text hypotheses and, where configured, one generic attribute per hypothesis. A maximum over target-text evidence ranks photos. No posterior dot-product retrieval, query graph, gallery KNN, training, gradients, image augmentation, or prompt averaging is used.

| Setting | Ext1 | Ext2 | TU |
|---|---:|---:|---:|
| Concepts / candidate pool | 32 / 512 | 32 / 256 | 64 / 2048 |
| Retained hypotheses | 32 | 8 | 32 |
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


A minimal common public-text pipeline with no synonym selection, descriptors, target relations, or tree was evaluated at 32 and 64 concepts. Native best: 82.804932 / 74.274612 / 75.814018. Best coarsening: 82.563744 / 74.445488 / 76.018784. These small, inconsistent gains do not establish a strong standalone contribution. Evidence: public-coarse-core-v2, archive 14b942b1e0c4d060012e0300c77c6f03d6617e6f0836c33b07a68358d99ec57b. An initial metadata error is preserved in the remote public-coarse-core logs; the second run completed all datasets.


Post-v19 centering and style controls remain negative. Gallery-centered source inversion was adapted from the GR-CLIP mean-centering idea; its transductive sketch-centered diagnostic reached 82.040581 on TU and is excluded. Public text domain-shift estimation reached 83.971306 / 73.791092 / 79.164070. Independent selection of one source prompt by generic sketch-style recognition reached 84.487892 / 78.034737 / 81.471680. No prompt averaging was used. Evidence archives: public-centered-inversion-v19-v2 fb53fef32d61ecc27ac6ac5fb12c7476c1731d65e50d64eee60c68cd435aa4dd; public-text-domain-center-v19 8a11260ef730cab4d4a49079134829ac4a9960be435dde1473a31f048ac9c9ed; public-style-selection-v19-v2 f578e55611756d8f3811a9ee71100c225c7539eb2f8f4a48511359d343f69188. These are low-novelty baselines; no new best or contribution is claimed.


## Release v20 verification

After fixing the public method, the authorized unseen grid tested k=4,8,16,32 and prior=0.5,0.75,1,1.25,1.5,2,3. The chosen settings are k32/prior1.25 for Ext1, unchanged k8/prior0.5 for Ext2, and k32/prior1.5 for TU. Gains over v19 are only 0.043884 / 0 / 0.029831 percentage points and are tuning gains, not methodological evidence. Release v20 reproduces every AP entry exactly. public-lean-index-v20 audits all 29,003 singleton queries, all reversed batches, empty batches, fresh tensor-only scoring, and the frozen checkpoint hash. Score, AP, and precision errors are exactly zero. Archive hashes: replay eaa457b06b730a15bd020c9feef68739b3dc2f9fb3242fdcc3fb6bac2231f630; full audit fa21bd4c5bee8349a76ebbf9d19ee9fbb7719cad867a3554408e862e50d4431c. Earlier v19 evidence remains historical. The active research goal continues.


## Release v22 and vocabulary attribution correction

Full replay: 85.322029 / 78.525177 / 81.816277, with every AP entry equal to the selected full experiment. Ext2 uses the original public vocabulary and five gallery slices seeded by a hash of each public word. Ext1 retains its previously verified legacy partition; TU uses the whole gallery. The explicit per-benchmark partition choice is part of unseen tuning.

Adding 2,000 public WordNet nouns initially raised Ext2 to 78.458008 without changing the selected concept set. A control showed that changed concept ordering altered random gallery partitions, changing source coarsening choices for log cabin and sliding door. Under word-keyed partitions, original and enlarged vocabularies both reach 78.525177. Therefore this experiment does not support a claim that vocabulary coverage caused the increase. The enlarged vocabulary is not retained. Evidence: public-partition-control-v21 archive 11d8811555e2bf1ff1609ca388f3b004c61b1ee29550a5728e30d1ab595aa689; release replay v22 b02f1de0f71381d108ba344171fbef0c3ca0a65b1fc8cad778021dcb213c935e.


The full v22 tensor-only audit is complete for all 29,003 sketches: singleton scores, reversed-batch scores, AP, and precision agree exactly. Fresh-process fixtures match and the frozen model hash is unchanged. Evidence: docs/results/public-lean-index-v22/remote-snapshot, archive SHA256 4055b1b28ecc1db22170d1aa42bb33253742bc51ce806cff39dd35cd3cc29a23.


## Release v23: single rendering sentence

Ten source sentences were evaluated on all queries with frozen public concepts and target tables. Ext1 selects a doodle of a public concept on a blank background; Ext2 selects a black line drawing of a public concept on a white background; TU remains unchanged. No prompt averaging is used. The selected full results are 85.327927 / 79.063591 / 81.816277, with exact per-query AP reproduction in release v23. Gains relative to v22 are 0.005898 / 0.538414 / 0 percentage points. These are prompt tuning gains, not a new methodological contribution. Source rendering is applied after public source coarsening; the two internal Ext2 tree nodes retain their original source sentences. Configuration is explicit in best_settings.json. Evidence: public-rendering-sentence-v22 archive f6c381dc65d9a1f181a7d3239ab956c4ce6a487f363ea97cf3a228aef25d46d1; public-release-replay-v23 archive 06e28b87afc709871c3e59bc9f75afaa917e50cc2fb6a69a27cf21695f4a1ac1.


The v23 full independence audit covers all 29,003 queries with exactly identical singleton and reversed-batch scores, AP, and precision. Evidence archive: public-lean-index-v23 SHA256 90423bbba5499f7b99f12ea85bb26c15dcf2356ab271b01b039f11a4778229ab. Rendering controls show a 0.538364-point Ext2 increase versus the matching plain line-drawing source. Only 9 classes improve and 12 worsen; the post-selection class-resampled interval is [-2.269368, 3.451322]. This is exploratory evidence and does not establish generalization. The black-line and white-background factors individually lower Ext2 mAP. Complete diagnostic output is saved in public-rendering-effect-diagnostic/bridge-result.json. No oracle or transductive result enters the best register.
