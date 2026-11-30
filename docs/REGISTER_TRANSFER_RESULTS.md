# Published register threshold: no qualifying B/32 tokens

This is an applicability check of a prior-art configuration, not a new method or a reproduction of the full register paper. The author configuration uses OpenAI CLIP B/16 and final-block norm threshold 30. The present checkpoint is OpenAI CLIP B/32.

Across 128 fixed gallery photos in each benchmark, no patch or CLS token exceeds 30. Maximum norms are 26.091 / 27.092 / 25.116, with median patch norms 16.313 / 16.456 / 16.513. Thus the released selection rule provides no register-neuron ranking here. A zero aggregate is not treated as an informative ranking. No token insertion or activation reassignment was run, and no threshold was lowered.

Threshold masks replay exactly under direct enumeration. Native features match the established caches within 1.763e-6. Model parameters remain unchanged and gradients are absent. All numerical work ran on offline Kaggle. This result is limited to the sampled images, checkpoint and released threshold; it does not refute register methods on other checkpoints or a separately justified selection rule. Sparse channel activation, observed in the preceding audit, is distinct from a high token norm.

[Protocol](REGISTER_TRANSFER_PROTOCOL.md) · [Verification](results/register-transfer/remote-snapshot/verification.json) · [Author repository](https://github.com/nickjiang2378/test-time-registers). Evidence archive SHA-256: `042c14db61d80e62682bb2f07b0f0fc9bf109326a7ce9ee25666ccde03361694`.
