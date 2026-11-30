# MLP-specific null intervention: no meaningful improvement

This is a diagnostic in frozen CLIP B/32, not a new method. All inference and numerical evaluation ran on offline Kaggle without gradients, training, parameter fitting or additional models.

The intervention edits only the input to block 11 ln_2, leaving the residual addition and the block's attention computation intact. Compared with the recomputed native forward, mAP changes by approximately -.179 / +.139 / -.117 points on the fixed 768-query pilots for Ext-1, Ext-2 and TU, with complete galleries. This is insufficient and inconsistent. The much worse matched-direction control establishes direction-specific sensitivity, not a useful retrieval improvement. No layer sweep or combination with smoothing follows.

The hook and explicit block forward agree exactly on the four-image fixture. Earlier block states and the original attention residual are unchanged, and the original tensor used in the residual addition is preserved. The FP64 matched-rotation checks pass. Native features replay the cached original/flip features within 1.139e-6. Cached AP replay is exact; small rank differences in recomputed native AP remain explicitly reported in the JSON. Independent ranking metrics agree within the original tolerance. Parameter fingerprints are unchanged and gradients are absent.

This closes the specific hypothesis that suppressing the white-canvas sparse direction only at this MLP input provides a meaningful SBIR improvement. It does not identify the direction as a semantic absence code or reject all path interventions. The earlier activation observations remain descriptive.

[Protocol](NULL_MLP_PATH_PROTOCOL.md) · [Verification](results/null-mlp/remote-snapshot/verification.json). Archive SHA-256: `2681243ae045ae4c6770ea040f83fa262f6b72b4a9b50d5f94ac3348fb3e0a8e`. Raw feature tensors remain on Kaggle with their hashes in the verification file.
