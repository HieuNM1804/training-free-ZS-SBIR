# Exact FCA closure does not change conjunctive retrieval

This is a feasibility diagnostic, not a new method or an mAP improvement. The public601-word posterior supplies competing noun hypotheses, not verified object attributes. Each gallery image contains its top16 words; a query uses its top1,4or8 words. All computation ran on offline Kaggle without gradients, training or encoder updates.

| Primary query size4,768 queries | Ext-1 | Ext-2 | TU-Berlin |
|---|---:|---:|---:|
| Empty extents | 174 | 208 | 138 |
| Median extent size | 34 | 16 | 57.5 |
| Mean precision, nonempty extents | 67.99% | 71.48% | 71.14% |
| Mean recall, all queries | 18.91% | 15.99% | 19.67% |
| Added words, nonempty extents | 1.63 | 1.65 | 1.15 |

Using8 query words makes469/499/451 extents empty, and mean recall falls to2.24%/1.22%/2.16%. A single word has no empty extents and more recall, but adding its closure adds no words. These are fixed-support diagnostics, not a threshold search or a retrieval ranking result.

Every query satisfies the Galois closure identity: the original and closed word sets have exactly the same gallery extent. Extensivity and idempotence also hold. Independent direct-set fixtures verify the convention that an empty extent has universal intent. Per-query statistics and source hashes were checked again before export.

Plain closure therefore cannot supply an independent retrieval mechanism. The results constrain this exact conjunctive adaptation only; they do not disprove fuzzy FCA, alternative incidence relations or other learned concept-lattice methods. No retrieval sweep follows this diagnosis.

[Protocol](FORMAL_CONCEPT_PROTOCOL.md) · [Verification](results/formal-concept/remote-snapshot/verification.json). Archive SHA-256: `edc7bdbd3b599ef34a379995f1529ae202c6fb2929628f22e20653836b74d64c`.
