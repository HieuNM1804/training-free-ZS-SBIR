# Reconnected, recovered and evaluated

The user connected a fresh Kaggle session on01/12/2026. Probe kaggle_reconnected-inventory_92c27eb80930 confirmed two T4 GPUs, mounted data/checkpoint and an empty working directory. Earlier kernel-access failures no longer block execution.

All CLIP caches were rebuilt on Kaggle. Sketchy staging used32 concurrent readers and TU used16; inference used both GPUs. Parameter hashes remained0a3e740da052f17eecc5516b852a053d5debb58d34b2b3ad95015d836c36bfa0. Saved query identities, class order, FINCH atoms and independent cuts were restored from archives. Only atom labels required by multicut were reconstructed in tree inputs; unused tree nodes were not regenerated. Transfers were hashed.

Recovery controllers124/158 and multicut controller229 completed. Workers358/359 are terminal/missing; verifier386 completed. This run includes the integer serialization fix and all three benchmarks. It is verified and negative; see [results](MULTICUT_TARGET_RESULTS.md). The interrupted console-only run is not separate evidence.

Current runtime root is /kaggle/working/clip-rank. Frozen caches, target vocabulary banks, donor neighbors and partition inputs are available. Large tensors remain remote; reports, source and compact evidence are exported. No local numerical fallback or new checkpoint was used.

The user revoked previously supplied AGENTS.md instructions. Current explicit constraints still require Kaggle-only numerical work, no gradients/training, honest novelty attribution and disclosure of label use. The research goal remains active because an independent novel method has not been established.