# ZLaP semantic propagation adaptation: negative result

This is a low-novelty adaptation of ZLaP (CVPR 2024), not a proposed contribution or a claim about its complete classification benchmark. All operations ran on offline Kaggle without gradients, training, parameter fitting or new checkpoints. A fixed Neumann series uses only sparse forward matrix multiplication; no gradient-based solver is used.

| Pilot 768; complete galleries | Ext-1 | Ext-2 mAP@200 | TU |
|---|---:|---:|---:|
| Native semantic baseline | 74.054 | 74.645 | 72.019 |
| Five text neighbors; no propagation | 67.482 | 70.746 | 64.843 |
| Separate-domain propagation | 63.520 | 63.851 | 60.674 |
| Joint image graph, paired text seeds | 63.524 | 63.873 | 60.675 |

The graph extension adds essentially no benefit over separate graphs. The sparse text readout already loses information relative to the original posterior; propagation loses more. This is not evidence that all label propagation fails, because the adaptation uses 601 public concepts and dot-product distribution retrieval rather than the paper's class prediction task. It is sufficient to reject this fixed control as a basis for the requested improvement. No parameter sweep or full-query confirmation is warranted by these results.

The published defaults k=5, gamma=5 and alpha=.3 are preserved. The same normalized mean sketch feature is used for all new arms. The original baseline retains its original mean of two view posteriors. The joint graph contains only 148 and 134 directed cross-domain image edges in the two Sketchy splits; joining raw visual graphs therefore barely couples the domains. Image-text similarities are powered, and all text seeds are fixed word identities. No extra baseline fusion or reranking is used.

The archived author graph functions were executed on a fixture. The normalized graph differs by 9.255e-9 at most; the propagated result differs from a dense linear-system solve by 4.391e-8. Actual relative residuals are around 3.4e-8. Canonical AP and independent rank evaluation agree within 2.384e-7. Query ordering, gallery labels and baseline replay pass on all benchmarks. Source, logs, per-query AP, graph statistics and class-bootstrap uncertainty are retained.

[Protocol](ZLAP_SBIR_PROTOCOL.md) · [verification](results/zlap/remote-snapshot/verification.json) · [author repository](https://github.com/vladan-stojnic/ZLaP). Evidence ZIP SHA-256: `0f19d8099455852db13346ce9ab3760295be8e03d4dda4f9778f0bc6a7ca6428`.