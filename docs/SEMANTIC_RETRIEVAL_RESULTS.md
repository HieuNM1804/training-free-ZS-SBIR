# Full original-only text retrieval results

Two reproducible alternatives are available. Text-context consensus keeps the original601 vocabulary and improves mean AP on all three benchmarks, but the gains are small and class-bootstrap intervals include zero. Text-concept MAP changes the retrieval rule and exceeds the original baseline substantially when supplied the target class names; matched-vocabulary dot explains most of that improvement.

| Full query/full gallery | Ext1 mAP | Ext2 mAP@200 | TU mAP |
|---|---:|---:|---:|
| Original601 baseline |74.58737|71.58935|72.74152|
| Text-context consensus,601 |74.76981|71.98057|74.00224|
| Target-name dot control |84.72179|74.70955|82.75809|
| Target-name concept MAP |84.55291|74.72264|82.67500|

Consensus uses geometric agreement of six drawing contexts and three photo contexts, query scale80 and photo scale100. Its final comparison remains a dot product of consensus concept posteriors; it is a text-readout baseline, not a newly invented similarity. MAP uses max_c a_c b_c instead of summing over concepts. Neither method changes image views, trains parameters, adds another model or uses donor64.

Consensus deltas are +0.18244/+0.39122/+1.26072. Class bootstrap2000,seed42 gives95% intervals [-0.93113,1.31173]/[-2.25394,2.81353]/[-0.01730,2.67495]. All include zero. Precision is75.83158/70.45872/74.85352; Ext1 precision is lower than baseline76.09042 despite higher mAP. These settings were selected on the supplied benchmarks, not independent held-out data.

MAP deltas versus the601 baseline are +9.96554/+3.13330/+9.93347. Versus target-name dot they are -0.16888/+0.01309/-0.08309. Therefore MAP is an alternative retrieval baseline, not evidence that max outperforms dot generally. The unordered unseen class names are explicitly used; instance labels only evaluate rankings. Do not compare its information budget to public601 without this disclosure.

All reported AP uses14179/12694/2130 queries and17100/12552/27262 gallery images. Ext1/TU use full AP and precision@100; Ext2 uses the existing AP@200 protocol and precision@200. Each standalone release was rerun on Kaggle and per-query AP replayed against its survey result. Consensus replay is exact. MAP replay passes2e-6. Canonical evaluator checks cover one query in each128-query batch, not every query, while metrics include every query.

Model hash before/after text encoding is0a3e740da052f17eecc5516b852a053d5debb58d34b2b3ad95015d836c36bfa0. Restored baseline AP matches the previous original-only cache exactly. Independent NumPy checks validate geometric consensus and maximum-product scores. Files and archived SHA-256 evidence are under results/text-context-consensus and results/text-concept-map. Original baseline remains on research/original-only-baseline at9ef1fc8.

See SEMANTIC_RETRIEVAL_RUNBOOK.md for modules and Kaggle execution. This study prioritizes experimental baselines, not novelty claims.

Release audit: both standalone releases now replay their survey AP arrays exactly. The NumPy checks pass. For target-name MAP the class-bootstrap delta interval versus the601 baseline is[5.05674,16.10494]/[-5.01989,9.60859]/[5.83181,15.00373]; Ext2 therefore also has uncertain class-level generalization despite its positive observed mean. No statistical significance across all benchmarks is claimed. The selected configurations are common across datasets and were selected after exploratory benchmark evaluation.

The text-residual trial finished before a Kaggle reset. Its negative result is recorded in the bridge status log but its full per-query tensors were not exported before reset; it is not part of the replay-verified release evidence. All final reported baseline candidates use exported and replay-verified full results.
