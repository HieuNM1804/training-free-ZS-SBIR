# Lexical centroid: a low-novelty prior-art diagnostic

Question: does retrieving descriptive text before semantic inference recover information lost by a finite noun bank? This is not a proposed contribution and not a full CaSED reproduction. CaSED uses a caption database, candidate parsing and a mixture of image/text candidate probabilities. Here only its top-10 caption-centroid construction is transferred, using an offline lexical database in place of captions.

Source: [CaSED, NeurIPS 2023](https://arxiv.org/abs/2306.00917), equations 2, 4 and 5. No extra visual or generative checkpoint is used.

All numerical work runs on offline Kaggle. Frozen OpenAI CLIP B/32, inference mode, FP32, no TF32, no gradients, fitting or parameter updates. The WordNet archive already on Kaggle supplies every noun synset. Two fixed corpora are built: first lemma only, and first lemma followed by its definition. Only nonempty ASCII records are retained for the existing tokenizer; exact duplicate texts are removed separately. Text is truncated to 75 content tokens with a terminal EOS, with truncation counts reported. No benchmark names or labels participate in corpus construction or text retrieval.

For each image view, retrieve the ten closest corpus text embeddings by native CLIP cosine and normalize their arithmetic mean. Encode the entire corpus once. Compare direct centroid cosine and the existing 601-coordinate semantic readout of these centroids. The latter retains the baseline drawing/photo banks, scale 100 and mean of two sketch-view probabilities. Direct centroid scores average the two query-view cosines. Names-only centroids control the effect of description-bearing language; they are not guaranteed to have an equal number of distinct corpus entries.

Use the first 256 queries from the established 768-query seed-42 pilot on each split, with complete galleries. Ext1 and TU use mAP over the full gallery; Ext2 uses the established mAP@200 convention. Baseline must replay the corresponding saved per-query AP values. Independently check metrics, centroid arithmetic and corpus indices; retain per-query AP and class-bootstrap intervals. Hash model parameters before/after text encoding. Large feature banks remain on Kaggle with hashes in the compact export.

This control cannot establish a new cross-domain mechanism even if it improves retrieval. Negative results apply only to this corpus, checkpoint, top-10 construction and readouts. Do not tune corpus size, K, scale or prompts after looking at this pilot.
