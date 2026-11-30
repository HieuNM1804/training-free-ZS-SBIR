# Native-token register recycling: rejected

This low-novelty mechanistic control keeps the original50 tokens and positions, reusing a native patch as a register receiver. It does not improve query-only retrieval. All inference, metric evaluation and numerical verification ran on offline Kaggle with frozen CLIP B/32, without gradients, training or parameter updates.

| Condition,256 fixed pilot queries | Ext1 | Ext2 | TU |
|---|---:|---:|---:|
| Native | 73.250 | 73.873 | 73.577 |
| Selected-neuron deletion | 72.547 | 74.141 | 73.432 |
| Recycling into kurtotic receiver | 72.741 | 73.244 | 73.457 |
| Shifted receiver | 72.791 | 73.200 | 73.046 |
| Shifted neurons | 73.255 | 73.653 | 73.581 |

Recycling changes mAP by approximately -0.509/-0.628/-0.119 points versus native. Keeping the original token count avoids the much larger insertion loss in the previous control, but does not establish a useful repair. The kurtotic receiver is not consistently superior to a shifted receiver and is below the shifted-neuron control on every split. No full run, layer/count/receiver sweep or gallery modification follows this result.

The receiver is selected from a separate native pass for each image view and remains fixed through the intervention pass. Selected neurons are exactly those archived by the prior gallery-only calibration. Native and deletion features replay that previous experiment exactly. The explicit per-sample edit fixture and native forward also agree exactly. CLS and nonselected coordinates remain unchanged by the activation edit, and all parameter hashes are unchanged. Cached baseline AP replays exactly. The controls therefore separate insertion effects from these specific activation transfers; they do not refute all possible register mechanisms.

[Protocol](NATIVE_REGISTER_PROTOCOL.md) · [Verification](results/native-register/remote-snapshot/verification.json). Archive SHA-256: `f775725d368e39239d3dc80c37d70e9389ad1b49261989fc0df599d1a9545d8a`. Sources, selected neurons, receiver indices, activation statistics, class-macro intervals and per-query AP are archived. Raw features remain on Kaggle with their hashes. This control is rejected and the main research objective remains unmet.
