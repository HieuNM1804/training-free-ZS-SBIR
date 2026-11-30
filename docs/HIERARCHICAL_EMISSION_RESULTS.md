# Hierarchical emissions: rejected against matched controls

This diagnostic uses true class groups and reduced, matched count samples. The figures below are class-correspondence accuracies, not retrieval mAP. All arithmetic ran on offline Kaggle without gradients, training, sampling latent parameters or fitting model parameters.

| Fixed condition | Ext1 row / assignment accuracy | Ext2 row / assignment accuracy | TU row / assignment accuracy |
|---|---:|---:|---:|
| Hierarchical shared base | 72.0 / 100.0 | 66.7 / 57.1 | 80.0 / 93.3 |
| Common categorical frequency | 100.0 / 100.0 | 85.7 / 100.0 | 93.3 / 100.0 |
| Observed-support Jaccard | 72.0 / 100.0 | 61.9 / 47.6 | 80.0 / 100.0 |
| Count cosine | 96.0 / 100.0 | 81.0 / 90.5 | 86.7 / 100.0 |

The more flexible hierarchical model performs worse than the common-frequency comparator on row correspondence and AUROC on all three splits. Its global AUROC is 0.9791/0.8838/0.9483, versus 0.9995/0.9683/0.9784 for common frequency. Allowing domain-specific frequencies around a shared latent base is therefore insufficient in this fixed construction. No concentration, sample-budget or vocabulary sweep follows; no unlabeled retrieval implementation is selected from this result.

Exact integration agrees with independent weighted quadrature within 1.12e-16. Enumerating all tiny paired sequences gives total probability 1.0000000000000002. Domain exchange and empty-sequence checks pass. Count subsampling replays exactly from the archived balanced histograms, and metric/assignment replay is exact. These checks establish implementation consistency, not model validity or novelty.

[Protocol](HIERARCHICAL_EMISSION_PROTOCOL.md) · [Verification](results/hierarchical-emission/remote-snapshot/verification.json). Archive SHA-256: `ed5d81d207ef7f18b54b0fe95e1a70ada6c8f62953295367e55ba37493f74906`. The archive retains code, the metric dependency, matrices, selected counts, assignments, reports and source/input hashes. The research objective remains unmet.
