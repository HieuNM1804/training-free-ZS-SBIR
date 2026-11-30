# Absolute-position interventions: rejected

This is a causal diagnostic of frozen CLIP B/32, not a proposed method. All inference and numerical verification ran on offline Kaggle without gradients, training or parameter updates. Each split uses the first 256 established pilot queries against its complete native gallery.

| Query encoding | Ext1 mAP | Ext2 mAP@200 | TU mAP |
|---|---:|---:|---:|
| Cached semantic baseline | 73.250 | 73.873 | 73.577 |
| Native forward replay | 73.250 | 73.873 | 73.577 |
| Mean patch-position code | 23.105 | 25.262 | 17.543 |
| Zero patch-position code | 18.232 | 20.430 | 13.282 |
| Permuted patch-position codes | 19.655 | 22.026 | 17.368 |

These fixed interventions severely damage retrieval. No parameter sweep, full evaluation or symmetric gallery intervention follows. The result rejects these specific repairs, not every hypothesis involving spatial information. Removing position codes also changes the input distribution of the frozen transformer, so the result does not establish that learned absolute positions are optimal for sketches.

Native custom forward matches the model exactly. Constant-position patch-permutation invariance errors are below 2.46e-7; simultaneous permutation of native tokens and positions is below 1.79e-7. CLS position is unchanged. Model parameter hashes before/after encoding are identical. Cached baseline AP replays exactly. The newly encoded native Ext2 baseline differs from cached mAP by about 0.000722 points because near-tied ranks can change under tiny feature differences; this does not affect the negative conclusion.

[Protocol](POSITIONAL_PRIOR_PROTOCOL.md) · [Verification](results/positional-prior/remote-snapshot/verification.json). Archive SHA-256: `46cac1f4b39bba81bafd2985ea06a576b2ac409dffecdb9c24c8a629e602f9a7`. Per-query AP, class-macro intervals, source and checks are archived; raw feature tensors remain on Kaggle with hashes. The research objective remains unmet.
