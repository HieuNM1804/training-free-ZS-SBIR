# Additional primary-source boundaries

Read on 30 November 2026. These are scope checks, not reproductions or a claim of exhaustive literature coverage.

- [TCLIP, XAI4CV 2026 workshop](https://xai4cv-workshop.github.io/xai4cv2026/assets/papers/PP26.pdf) exposes token-level patch relevance. The published pipeline additionally uses shifted images and a fitted GMM for heatmaps. No numerical reproduction was run here. Interpretability maps alone would not establish a retrieval contribution.
- [MovMF-CLIP, July 2026 preprint](https://arxiv.org/abs/2607.13660) estimates mixture coefficients, directions and concentration parameters using EM. It is relevant to the geometry of CLIP, but that fitted model is outside the current no-training protocol. No experiment was run.
- [LiRA-CLIP, CMC 2026](https://www.techscience.com/cmc/v88n1/67271/html) uses few-shot supervision and a reliability calibration layer. Its training-free terminology does not imply a label-free ZS-SBIR setting. No experiment was run.
- [FiNDR, CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/html/Demidov_Thinking_Beyond_Labels_Vocabulary-Free_Fine-Grained_Recognition_using_Reasoning-Augmented_LMMs_CVPR_2026_paper.html) is relevant to vocabulary-free recognition but introduces reasoning through a multimodal language model. Only its abstract and repository listing were screened; its full algorithm has not yet been audited. It is not a basis for claiming a CLIP-only contribution or resuming Florence.

The earlier concept-probing work already checked both approximate and algebraically accurate readout preimages. Those pilots did not beat shuffled-concept controls. The new relational-geometry audit likewise distinguishes correlation from correspondence recovery. These negative controls narrow specific constructions; they do not prove an impossibility result for training-free ZS-SBIR.
