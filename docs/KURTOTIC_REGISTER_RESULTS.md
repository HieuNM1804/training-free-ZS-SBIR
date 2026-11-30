# Kurtotic-token register transfer: rejected

This is a low-novelty adaptation of test-time registers, not a reproduction of the published OpenCLIP B/16 configuration. It substitutes maximum-kurtosis token selection for the released norm threshold, which selected no tokens in the earlier B/32 audit. All inference, calibration and numerical verification ran on offline Kaggle without gradients, training or parameter updates.

| Query condition, 256 fixed pilot queries | Ext1 | Ext2 | TU |
|---|---:|---:|---:|
| Native | 73.250 | 73.873 | 73.577 |
| Extra token, no activation edits | 69.041 | 67.731 | 65.384 |
| Selected-neuron deletion | 72.547 | 74.141 | 73.432 |
| Selected-neuron relocation | 68.752 | 70.084 | 64.702 |
| Shifted-neuron relocation | 68.550 | 68.103 | 65.211 |

Relocation reduces mAP by 4.498/3.788/8.875 points. Its class-macro bootstrap intervals versus native are below zero on every split. It improves over the token-insertion control on Ext2, but remains substantially below native and deletion. No full run, count/layer sweep or symmetric gallery intervention follows.

At block10, median top-four centered energy in the most kurtotic patch is 0.8375/0.8369/0.8353 for native and 0.8388/0.8386/0.8419 for relocation. Thus the sparse patch code is not removed by this adaptation. At the final block the corresponding values are 0.6887/0.6893/0.6805 and 0.6812/0.6823/0.6774. These descriptive changes do not demonstrate relocation of a semantic absence code. The extra token itself also changes the frozen network computation and has a large negative retrieval effect.

The activation edit matches the actual author hook exactly on a multi-image fixture. It preserves CLS, zeros selected original patch activations, and assigns one signed extremum across selected coordinates to the register. Native forward matches exactly. Parameter hashes remain unchanged; cache features pass the declared tolerance and baseline AP replays exactly. Calibration means replay exactly from the saved activations. Fixed class-macro intervals and all per-query AP values are retained.

[Protocol](KURTOTIC_REGISTER_PROTOCOL.md) · [Verification](results/kurtotic-register/remote-snapshot/verification.json). Archive SHA-256: `6f77359f2b27470e4f9b7eb72e98064a70403edc3fcb9ea2740977c4de3ad8f2`. Raw features and calibration activation tensors remain on Kaggle with hashes; compact statistics, selected neurons, sources and AP are archived. This configuration is rejected; the result does not refute the original register paper or every sparse-code intervention.
