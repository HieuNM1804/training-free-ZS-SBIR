# Multicut transfer rejected after verified pilot

The coarsened multicut adaptation fails on all three benchmarks. It is low novelty and is not selected for further development. All numerical work ran on the reconnected offline Kaggle session with two T4 GPUs. No gradients, training, checkpoint updates or instance labels in construction were used.

| Fixed 768-query pilot; full galleries | Ext1 | Ext2 AP@200 | TU |
|---|---:|---:|---:|
| Augmented target-name semantic | 80.697 | 76.816 | 77.508 |
| Augmented semantic + donor64 | 83.895 | 79.225 | 81.258 |
| Archived FINCH atoms | 84.129 | 78.292 | 79.261 |
| Archived independent tree cut | 84.418 | 79.921 | 79.603 |
| Multicut, independent, common cost scale | 14.617 | 14.011 | 32.780 |
| Multicut, joint, semantic group readout | 15.495 | 14.011 | 31.974 |
| Multicut, joint, same-group priority | 21.846 | 53.940 | 38.857 |
| Multicut, independent, separate cost scales | 37.270 | 21.160 | 52.574 |

All rows use the same augmented vocabulary. Original atoms and tree are frozen from the earlier public-vocabulary run. The strongest row differs by benchmark; no per-benchmark selection is presented as a method. These pilot results are distinct from the confirmed full target-name-plus-donor scores84.404/77.509/82.268.

The transferred joint min-max calibration makes every within-sketch edge positive on every split. The independent sketch graph consequently has a unique optimum with all nodes in one cluster: every nontrivial cut severs a strictly positive edge and increases the objective. This is a property of this cost construction, not merely an unfortunate greedy trajectory. Joint inference also collapses sketches to one cluster empirically. Only17.85%/22.72%/7.30% of cross-domain edges are positive. Separate scaling avoids total sketch collapse, but still produces only7/8/12 sketch clusters and remains far below semantic retrieval. This does not establish that all multicut models fail for SBIR.

Joint-minus-common-cost-independent deltas are+0.878/0.000/-0.806, with class-bootstrap95% intervals[-2.228,4.291], [0,0], [-2.516,0.166]. There is no supported positive benefit from cross-domain edges. No cost-bias sweep or donor stacking follows this failure.

Primary reference: [Prasse et al., WACV2025](https://arxiv.org/abs/2412.01296), [author code](https://github.com/KathPra/MP4VisualFrameDetection), revision e8e589acba73f673e9a0c8b53a914728cb97ee18. This transfers the fixed0.5 calibration and greedy additive edge contraction to FINCH atom centroids; it is not a full reproduction of the source task or graph population.

Independent scalar costs match exactly. Replay recomputes every merge gain from original costs, validates maximal positive gains, final partitions, objective telescoping and absence of a remaining positive pair merge. These checks do not certify global optimality of the joint multicut. Canonical AP/precision checks pass; augmented baseline/donor AP reproduce archived full-run subsets within2.39e-7. Recovered native baseline subsets match within1.79e-7; path/label identities and parameter hashes match.

A reporting issue was corrected after scoring: joint cluster IDs have gaps within one domain, so the generic quality function counted empty rows. The verifier compacts IDs only for purity/B-cubed diagnostics. Rankings, partitions and AP tensors are unchanged. Original reports are preserved verbatim, including nonfinite quality entries. Archived evaluation source is the originally executed version; repository evaluation.py includes the diagnostic fix for future reproduction.

[Protocol](MULTICUT_TARGET_PROTOCOL.md) · [Verification](results/multicut-target-control/remote-snapshot/verification.json) · [Reporting repair](results/multicut-target-control/remote-snapshot/quality-reporting-repair.json). Archive SHA256:0d0098b9c0392fbd51a210e503bf0641c6daea5b1b09155a2607e968ad82ff4a. Source, graphs, partitions, per-query metrics, logs and recovery evidence are archived. The research objective remains incomplete.
