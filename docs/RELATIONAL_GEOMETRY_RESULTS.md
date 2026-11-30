# Oracle relational geometry: spectral matching rejected

True class labels form the centroids in this diagnostic. These are correspondence accuracies, not retrieval mAP or deployable zero-shot results. All arithmetic ran on offline Kaggle with cached frozen CLIP B/32 features, without training or gradients.

| Representation and measurement | Ext1 | Ext2 | TU |
|---|---:|---:|---:|
| Native, direct centroid assignment accuracy | 100.0% | 100.0% | 93.3% |
| Native, spectral assignment accuracy | 8.0% | 14.3% | 3.3% |
| Native, edge Pearson correlation | 0.460 | 0.672 | 0.439 |
| Semantic, direct centroid assignment accuracy | 100.0% | 100.0% | 93.3% |
| Semantic, spectral assignment accuracy | 4.0% | 9.5% | 10.0% |
| Semantic, edge Pearson correlation | 0.333 | 0.598 | 0.849 |

Within-domain split halves give much higher edge correlations, yet spectral assignments are not uniformly reliable there either. Native query-half matching is 100.0/90.5/70.0%; semantic query-half matching is 88.0/81.0/33.3%. Thus the failure includes sensitivity of this spectral rule, and is not a refutation of every relational alignment algorithm. Direct centroid assignment is a separate control with access to the common feature coordinates, which spectral matching discards.

All cross-domain edge correlations exceed their fixed node-permutation null at empirical p <= 0.004. Correlation alone therefore does not establish identifiable or useful class correspondence. Identity can even have larger graph residual than an incorrect permutation, as observed for semantic Ext1 and TU. No spectral hyperparameter sweep or retrieval method is selected from this result.

The exact permuted-graph fixture and exhaustive linear assignment fixture pass. Original graph expressions replay bit-for-bit. An initial export check used a shared-operand matrix product and failed bitwise equality; the original expression uses separately normalized operands. The corrected audit retains exact original-expression replay and additionally verifies explicit scalar-product summation within 1e-12. Both error measurements are recorded in graph-replay.json; no evaluation scores were changed to pass the export check.

[Protocol](RELATIONAL_GEOMETRY_PROTOCOL.md) · [Verification](results/relational-geometry/remote-snapshot/verification.json) · [Graph replay](results/relational-geometry/remote-snapshot/graph-replay.json). Compact archive SHA-256: `ef0338f21a8a007150c54365a3cc23cf8f895d7f7352f3dc6c048670aaae5d9b`. Full centroids remain on Kaggle with hashes in artifact-hashes.json. The compact archive contains graph matrices, assignments, eigenvector affinity matrices, permutation nulls and sources.
