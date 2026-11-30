# Generative evidence: contribution boundary

The current caption experiment is a diagnostic. It does not select a new method and cannot establish novelty by itself.

| Primary source | Relevant existing mechanism | Consequence for this project |
|---|---|---|
| [Vision-by-Language, ICLR 2024](https://github.com/ExplainableML/Vision_by_Language) | Caption-based conversion of visual queries into text for composed retrieval | Captioning a sketch and encoding the sentence is a low-novelty control. The current pilot does not replicate its LLM rewrite stage. |
| [Visual Contrastive Decoding, CVPR 2024](https://openaccess.thecvf.com/content/CVPR2024/html/Leng_Mitigating_Object_Hallucinations_in_Large_Vision-Language_Models_through_Visual_Contrastive_CVPR_2024_paper.html) | Decoding contrasts original and distorted visual conditions to reduce hallucination | A blank-image or corrupted-image logit subtraction is not an independent contribution. The present blank caption is only a null control. |
| [MeaCap, CVPR 2024](https://openaccess.thecvf.com/content/CVPR2024/papers/Zeng_MeaCap_Memory-Augmented_Zero-shot_Image_Captioning_CVPR_2024_paper.pdf) | Memory-derived concepts guide zero-shot captioning; training-free and text-trained variants are distinct | Selecting words from gallery memory and generating a sentence already has substantial prior art. No training variant is allowed here. |
| [FreeGR, EMNLP 2026](https://aclanthology.org/2026.emnlp-main.2202/) | Training-free generation of document identifiers with compatible contexts and decoding | Constraining generation to a gallery index is not automatically novel. Its text-retrieval results do not establish effectiveness for SBIR. |
| [Florence-2 model release](https://huggingface.co/microsoft/Florence-2-base) | Frozen image-conditioned generation using task prompts | The additional model supplies new pretrained evidence. A gain cannot be attributed solely to an inference algorithm. |

The unresolved empirical question is narrower: does a frozen generator recover object evidence in sketches that the existing CLIP vocabulary reader fails to express? The two caption readouts, a shuffled-caption control, a blank-image control and baseline replay test that question. They do not demonstrate calibrated uncertainty, causal grounding, cross-domain invariance, or a new inference principle.

If generated captions help, a future proposal must explain which intrinsic sketch ambiguity is resolved and show that its own mechanism improves over plain caption retrieval with the same checkpoints. If captions fail, inspect the retained strings and separate naming errors from readout failures before rejecting the entire generative family. No claim of methodological novelty is made before that evidence exists.
