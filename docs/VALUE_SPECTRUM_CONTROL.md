# Frozen value-spectrum control

This is a prior-art diagnostic, not a novel retrieval method. OTI was never executed and is now closed: the user strictly prohibits gradients and training. The previous goal turn made progress through verified experimental artifacts; no currently running pilot was inherited. A fresh Kaggle job confirmed two T4 GPUs, the existing checkpoint and cached features.

Question: do lower singular components of the value-output map damage sketch retrieval? SITH motivates analysis of individual VO directions; LASER provides precedent for removing weak singular components. SITH's classification recipe uses target class names and a different checkpoint/dictionary, so this is not a reproduction of its reported accuracy.

For each head, factor M = Wo Wv using thin QR and a 64 by 64 SVD. Retain the leading 16, 32 or 48 output singular directions at one of blocks 6, 9 or 10. Controls retain an equally sized seeded random subset of the same singular basis. Preserve QK, value and output biases, all checkpoint tensors, text banks, gallery embeddings and the canonical evaluator. A hook adds the missing linear correction to native attention output. Rank 64 must reproduce the native embedding within floating-point tolerance.

Use the existing seed-42 sample of 768 queries per split and the entire gallery. Gallery labels enter metrics only. Do not claim independence from earlier selection: these samples and layers have appeared in previous diagnostics. No TU evaluation. All inference and decomposition run in Kaggle offline.

Advance only if one leading-spectrum configuration improves both splits, beats its corresponding random-subspace control, and has a plausible path toward the requested 4–5 points. An improvement confined to one split or numerical noise does not support development. Spectral truncation alone cannot be claimed as novel.

Sources: [SITH official classification protocol](https://github.com/frangente/SITH/tree/main/experiments/classification); [LASER, ICLR 2024](https://proceedings.iclr.cc/paper_files/paper/2024/hash/4c2092ec0b1370cce3fb5965ab255fae-Abstract-Conference.html).
