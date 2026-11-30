# Panda negative augmentation: no advantage over mean subtraction

This is a low-novelty transfer of the released frozen CLIP path of Panda, not a new contribution or full classification reproduction. All inference and numerical verification ran on offline Kaggle without gradients, training or parameter updates. Query batches contain32 sketches and their flips; the control is transductive within each fixed batch.

| Condition,768 fixed pilot queries/full gallery | Ext1 | Ext2 | TU |
|---|---:|---:|---:|
| Cached semantic baseline | 74.054 | 74.645 | 72.019 |
| Native forward | 74.054 | 74.645 | 72.019 |
| Panda composite offset | 74.087 | 75.107 | 73.724 |
| Original batch mean offset | 75.159 | 75.423 | 74.653 |
| White-canvas offset | 73.708 | 74.387 | 71.626 |

Panda changes mAP by +0.033/+0.462/+1.705 points relative to the cached baseline. It is below the original-batch-mean control on every split, so this experiment does not support a special contribution from negative composite construction. Both controls use the same beta0.6 and unnormalized corrected feature readout. No beta, patch-size, batch-size or order sweep follows; no full-query improvement is claimed.

The actual author shuffle function passes a synthetic provenance fixture: outputs use the same patch positions and exclude the sampled base image at every position. Replaying stored features and offsets reproduces the checked probability outputs exactly. An independent expansion of the centered-feature logits agrees within the declared FP32 tolerance. Parameter hashes remain unchanged, cached baseline AP and sample identities replay exactly, and independent retrieval metric checks pass. Near-tie differences in the newly encoded native baseline are recorded rather than hidden.

[Protocol](PANDA_SBIR_PROTOCOL.md) · [Verification](results/panda-sbir/remote-snapshot/verification.json). Archive SHA-256: `40697ed900e46230f6417c3d9c91f355c5a3d6474d646778cdb39a86006e9010`. Sources, offsets, class-bootstrap comparisons and per-query AP are archived; raw features remain on Kaggle with hashes. The new-method research objective remains unmet.
