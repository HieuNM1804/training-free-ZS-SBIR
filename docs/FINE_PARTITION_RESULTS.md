# Finer atoms: restriction ablation

This is a low-novelty control, not a new method. All computation ran on offline Kaggle, without gradients, training or model fitting. The sole mechanism change is allowing the existing Bayesian tree-cut inference to split down to the finest FINCH atoms.

| Pilot 768; complete galleries | Ext-1 | Ext-2 mAP@200 | TU |
|---|---:|---:|---:|
| Semantic baseline | 74.054 | 74.645 | 72.019 |
| Previous coarse cut | 81.366 | 79.907 | 76.257 |
| Finest atoms without cut inference | 77.898 | 77.323 | 76.083 |
| Fine cut in both domains | 81.670 | 78.810 | 77.037 |
| Fine sketch cut, coarse photo cut | 83.050 | 78.332 | 76.658 |
| Coarse sketch cut, fine photo cut | 80.671 | 79.868 | 76.647 |

Fine cut improves sketch group purity from .855/.806/.854 to .906/.856/.870, but this does not yield a consistent retrieval gain over coarse cut. Both-domain fine cut changes mAP by +.305/-1.097/+.781 points. The semantic evidence objective increases in every domain, yet the retrieval objective does not. More faithful optimization of this fixed likelihood is therefore insufficient evidence for a useful new mechanism.

The finest FINCH atoms number 2073/1965/316 for sketches and 3790/3173/3785 for photos. Fine inference selects 353/338/76 and 177/217/169 groups respectively. Coarse partitions rebuilt with budget 128 match their saved labels exactly. Their AP and baseline AP also replay exactly. A three-cut fixture agrees with exhaustive enumeration, and every expanded-tree optimum has evidence no lower than the coarse optimum. Independent AP checks differ by at most 2.981e-7.

All arms retain the native semantic tie breaker. Group purity uses labels only after inference and is not a method input. These are pilot results; no full-query improvement or novelty is claimed. No benchmark-specific selection between asymmetric arms is made.

[Protocol](FINE_PARTITION_PROTOCOL.md) · [verification](results/fine-partition/remote-snapshot/verification.json). Evidence ZIP SHA-256: `e4ee5e74e95d28b368bd324382b1cf8b50e94ab3fa5bb4cd7b3c3e3a9fdeafc5`.