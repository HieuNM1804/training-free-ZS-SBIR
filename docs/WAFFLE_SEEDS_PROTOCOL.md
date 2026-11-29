# Fixed-seed robustness audit, low novelty

Keep the existing 15-word WaffleCLIP-SBIR adaptation. Add descriptor seeds 7, 19, 73 and 101, keeping seed 42 as the previously inspected reference. Query sampling remains seed 42, 768 queries per split, full gallery. No seed is selected as the new method. Report every seed and the arithmetic average over the five seeds, without interpreting them as five independent datasets.

All numerical work runs in Kaggle offline with the same frozen OpenAI CLIP ViT-B/32. No gradients, training, external word corpus or new checkpoint. Shared descriptors across both domains and all 601 concepts; preserve the existing mean-text-feature scoring. Hash model parameters before and after inference. No TU-Berlin inspection or tuning is planned for this audit.

The purpose is to test whether the small prior-art gain depends on a particular descriptor draw. It is not a new contribution or a path to claiming novelty through prompt search.
