# Lexical centroid control: rejected

This partial CaSED-inspired diagnostic does not improve ZS-SBIR. It is not a full CaSED reproduction and not a proposed contribution. All inference, metric evaluation and numerical verification ran on offline Kaggle, with frozen CLIP B/32 and no gradients or training.

| Fixed condition | Sketchy Ext1 | Sketchy Ext2 | TU-Berlin |
|---|---:|---:|---:|
| Semantic baseline | 73.250 | 73.873 | 73.577 |
| Name centroid, direct cosine | 59.809 | 62.174 | 57.713 |
| Name centroid, semantic readout | 54.871 | 51.466 | 54.260 |
| Name + definition centroid, direct cosine | 57.290 | 60.318 | 55.574 |
| Name + definition centroid, semantic readout | 57.734 | 55.331 | 56.700 |

These are the first 256 established pilot queries per split against complete galleries, not full benchmark results. Every variant has a class-bootstrap delta interval below zero. Definitions help relative to names for the semantic readout, but neither supports this route to improvement. Corpus cardinalities differ, so that comparison is not a controlled estimate of description content alone. No top-K, scale or corpus sweep follows this negative pilot.

WordNet supplied 82,115 noun synsets, yielding 67,186 distinct name strings and 82,114 name-plus-definition strings. Thirty definitions exceeded the content-token limit and were truncated with EOS retained. Numerical checks include exact baseline AP and query/gallery identity replay, independent centroid arithmetic and ranking metrics, and identical model parameter hashes before/after encoding. Reference text features differed by at most 3.28e-7. The two encoding jobs took about 169 and 173 seconds on the two Kaggle T4 GPUs.

This result identifies a failed corpus/readout transfer; it does not establish a limitation of full CaSED or of all text retrieval. [Protocol](LEXICAL_CENTROID_PROTOCOL.md) · [Verification](results/lexical-centroid/remote-snapshot/verification.json). Archive SHA-256: `1a9f7c0e2340179ab2cf8b37bc0af2e294fdf556e87e256ce62827985b683e81`. Large banks and centroids remain on Kaggle with hashes in the verification file. The novel-method research objective remains unmet.
