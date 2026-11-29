# Value-output spectral truncation did not improve retrieval

Kaggle offline, two Tesla T4 GPUs, frozen OpenAI CLIP ViT-B/32. One split ran per GPU. Each split used the existing seed-42 random sample of 768 sketches and its complete gallery. These are repeatedly inspected pilot queries, not an independent held-out result. No TU-Berlin evaluation was performed.

| Condition | Ext-1 mAP / P@100 | Ext-2 mAP@200 / P@200 |
|---|---:|---:|
| Cached Semantic Dot | 76.4591 / 78.4141 | 71.6336 / 69.6146 |
| Native eager replay | 76.4558 / 78.4128 | 71.6267 / 69.5970 |
| Keep 48 leading VO directions, block 10 | 76.2930 / 78.5859 | 71.0606 / 69.4440 |
| Keep 48 random VO directions, block 10 | 75.9334 / 77.9167 | 70.4857 / 68.2122 |

All nine leading-spectrum configurations lost mAP on both splits. The least damaging shared configuration lost 0.1661/0.5730 points versus the cached baseline. Leading directions were less damaging than random directions of the same rank, but this does not establish domain-specific noise: their retained energies differ. The result rejects this concrete truncation mechanism, not every possible spectral intervention.

For each attention head, the hook projects its value-output message onto selected left singular vectors of Wo Wv. QK scores and all affine bias terms remain unchanged. The original checkpoint tensors are not edited. Rank-64 reconstruction gave maximum embedding errors 0.000422/0.000439 against the native eager path, reflecting floating-point differences. Native cache replay is included to quantify execution differences. No positive gain is inferred from differences of this size.

The original evaluator applies cosine normalization. As in the baseline protocol, rankings are formed from raw semantic dot products and passed to that evaluator through monotonically decreasing unit-vector scores. Sketch probabilities average the original and flipped view probabilities. Labels are used only after rankings are formed.

`verification.json` records 40 checked configurations. The check verifies AP, precision, paired deltas, unique query indices, tensor checksums and source-manifest equality in the Kaggle runtime. It does not establish novelty or statistical generalization. The exported archive SHA-256 is `3523cef2c5a8814c72092830060fe8f81df8838a5eda5f57a209b099e5d04dcf`.

This control is motivated by [SITH](https://arxiv.org/abs/2603.24653) and [LASER](https://proceedings.iclr.cc/paper_files/paper/2024/hash/4c2092ec0b1370cce3fb5965ab255fae-Abstract-Conference.html). It is not an exact reproduction of either paper. SITH's classification protocol uses target-class embeddings; this experiment uses no target-class names. Spectral truncation itself is prior art and cannot be claimed as a new ZS-SBIR contribution. The active objective remains unmet. The user has now strictly prohibited gradients and training, including pseudo-token optimization. OTI is closed and must not be run.
