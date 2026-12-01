# Eligible inductive best: public vocabulary only

Latest full-run best:79.732491/74.774223/78.514229 (Ext1/Ext2/TU). Benchmark-specific parameters: Ext1 uses public-coverage-scale/coverage70.0_line_m24_bias0.5; Ext2 uses public-gloss-query/name_gloss_m32_bias0.0; TU uses public-coverage-scale/coverage70.0_line_m64_bias0.5. Ext2 uses public WordNet definitions in the target text only. The other two use name-only target prompts. The gallery balancing solver temperature is0.05 and the final photo score is log-softmax of100 times the chosen text-image similarity.

The fixed20558-word Open Images catalogue is constructed without target labels. Greedy gallery coverage chooses concepts from2048 public candidates ranked by gallery evidence. Source prompts are individual templates, never averaged. Inference has no benchmark labels, target class strings, split identity, query statistics or neighbors. Labels appear only in the evaluation wrapper. Full queries are14179/12694/2130 and gallery sizes17100/12552/27262.

These are the best completed eligible experiments so far, not a published-SOTA claim. Different parameters were selected on the supplied unseen benchmarks. Old84.68/76.20/82.72 results and all higher closed-vocabulary/transductive scores are excluded from this register because they used target names or other queries. Previous baseline74.58737/71.58935/72.74152 remains a separate semantic-posterior reference.

Latest method state is supported by raw full AP arrays, singleton checks on64 fixed queries per configuration, zero-strength control replay, immutable public vocabulary hash, and remote source files. Complete verification and archive transfer are being retained in docs/results. The task remains active until the user requests stopping.
