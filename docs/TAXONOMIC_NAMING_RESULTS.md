# Taxonomic name correspondence: diagnostic result

This is a diagnostic using the established Wu-Palmer measure, not a new method. All calculations ran on offline Kaggle without gradients, training or fitted parameters. Names were nominated from fixed partitions; first WordNet noun senses were selected without benchmark labels.

| Class-macro group discrimination AUROC; mapped groups only | Ext-1 | Ext-2 | TU |
|---|---:|---:|---:|
| Literal name equality | .6880 | .6515 | .6814 |
| WordNet Wu-Palmer | .9129 | .9028 | .8289 |
| Paired-prompt CLIP similarity between names | .9624 | .9566 | .9855 |
| Existing 601-word group posterior dot product | .9951 | .9911 | 1.0000 |

Semantic relatedness recovers information lost by literal name equality, but that information is already captured more accurately by CLIP and the existing semantic control. The taxonomy advantage over literal equality therefore does not support a new ontology-based mechanism. On TU, taxonomy is worse than the existing semantic evidence by .1711 class-macro AUROC, with class-bootstrap interval [-.3178,-.0551]. Restricting both groups to purity at least .8 preserves the same ordering.

Coverage is incomplete: mapped sketch/photo groups are 26/36 of 49/49 on Ext-1, 26/32 of 46/45 on Ext-2, and 36/27 of 52/59 on TU. Covered image fractions are .530/.790, .615/.678 and .762/.446. The high semantic AUROC is conditional on those mapped groups; it must not be generalized to all groups or interpreted as image retrieval mAP. Majority labels define the diagnostic target only and can conceal within-group errors. First-sense ambiguity is another limitation.

All score matrices and group identities were retained. AUROC was independently verified by direct positive-negative comparisons including ties, and all statistics exactly replay from the exported tensors. Name nominations reproduce the preceding experiment. The WordNet archive hash is cbda5ea6eef7f36a97a43d4a75f85e07fccbb4f23657d27b4ccbc93e2646ab59. No full-query mAP experiment is warranted for this taxonomy score.

[Protocol](TAXONOMIC_NAMING_PROTOCOL.md) · [verification](results/taxonomic-naming/remote-snapshot/verification.json). Evidence ZIP SHA-256: `b1a9ec704de136952fdb7ef2f71a02eefb09b1a478c399cd16cae32db6ea3183`. Primary references: [Wu and Palmer, ACL 1994](https://aclanthology.org/P94-1019/) and [NLTK WordNet documentation](https://www.nltk.org/howto/wordnet.html).