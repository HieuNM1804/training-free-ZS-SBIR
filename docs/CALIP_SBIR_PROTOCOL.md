# CALIP-SBIR prior-art control: low novelty, further development required

Reproduce the forward-only equations in the official CALIP zero-shot implementation, adapted from classification to the existing 601-concept semantic retrieval channel. This is an explicitly low-novelty baseline, not the requested novel contribution. CALIP-F, training, gradients, learned prompts and labelled support data are excluded.

Read normalized global and spatial features after the native final visual block. Compute A=2 V T^T. Normalize A across locations to obtain adapted text features and across concepts to obtain adapted visual features. Pool adapted visual features by the released mean-plus-maximum operation. Compute the original global logits and the two adaptive logit branches exactly as in run_imagenet.py. No internal checkpoint tensor is modified.

Use beta2 in {0.1,1,2} and beta3 in {0.001,0.01,0.1}; primary pair is (1,0.01). These fixed control settings are not claimed to be the paper's optimal settings. Run query-only and both-domain adaptations. Uniform attention at the primary pair and native replay are controls. Each sketch is independent; there is no query memory. The 601 names are public vocabulary, not benchmark class names.

Two Kaggle T4 GPUs handle the two Sketchy splits. Cache five logit branches once per image and view, then evaluate the fixed grid. Use the existing seed-42 sample of 768 queries and the complete galleries, original KD metrics, FP32 with TF32 disabled, and average sketch probabilities across original/reflected views. Native forward must agree within 1e-5; parameter hashes must be unchanged and all gradients absent.

If no common configuration improves both splits and beats its relevant controls, stop this adaptation without increasing the grid. A gain remains prior art and cannot be promoted as a contribution based on attention or weighted fusion. Do not tune using TU-Berlin. Source: https://github.com/ZiyuGuo99/CALIP, especially run_imagenet.py and clip/model.py, inspected 30 November 2026.
