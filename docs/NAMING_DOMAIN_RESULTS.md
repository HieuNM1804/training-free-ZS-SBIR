# Naming evidence sources: negative transfer result

This is a low-novelty ablation, not a proposed method. All computation ran on offline Kaggle without gradients, training or fitted parameters. The frozen independent partitions and 20,558-word public bank are unchanged.

| Pilot 768, complete galleries | Ext-1 | Ext-2 mAP@200 | TU |
|---|---:|---:|---:|
| Semantic baseline | 74.054 | 74.645 | 72.019 |
| Photo-nominated names | 82.346 | 75.303 | 77.501 |
| Sketch-nominated names | 79.093 | 70.791 | 79.912 |
| Literal name intersection | 33.505 | 35.899 | 33.565 |
| Name union | 79.027 | 72.786 | 76.245 |

Photo selects 43/38/49 names; sketch selects 40/38/42. Their literal intersection contains only ten names in every benchmark, and discards most useful concepts. The union also underperforms photo-only naming on every benchmark. Sketch nominations improve TU but harm both Sketchy splits. These data reject a universal remedy based on a literal intersection, union, or simply switching the source domain. They do not reject semantic correspondence between different names: that mechanism was not measured here.

The photo arm exactly replays the preceding independent-naming AP on all benchmarks. Baseline AP replay is also exact; all independent metric checks pass with error at most 2.981e-7. Candidate lists and class-bootstrap intervals are archived. Sketch nomination uses all unlabeled sketches and is transductive. No full-query result is claimed and no benchmark-specific choice is made.

[Protocol](NAMING_DOMAIN_PROTOCOL.md) · [verification](results/naming-domain/remote-snapshot/verification.json). Archive SHA-256: `b4d10e58ded1a5cfc01a7345ba971bbf578e11d589d3698a7452f9d31ddd845d`.