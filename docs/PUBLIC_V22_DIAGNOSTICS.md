# Diagnostics around public text retrieval v22

The eligible project best is 85.322029 / 78.525177 / 81.816277 on full Ext1 / Ext2 / TU. Every numerical operation ran on offline Kaggle. The original frozen CLIP ViT-B/32 checkpoint is unchanged. True target names and labels are absent from inference, each query is independent, and images are not augmented. Per-benchmark unseen hyperparameter selection is explicitly allowed and disclosed. These results are a tuned baseline, not a novel methodological contribution or a verified published-SOTA claim.

## Frozen dense readout control

The MaskCLIP-inspired control uses the final block value projection, residual, MLP, layer normalization, and CLIP projection from the frozen ViT. This adapts the public MaskCLIP equations; it does not reproduce the complete segmentation method. It changes the query readout while keeping the public target index fixed.

Full results for all-patch means: 28.821928 / 23.595207 / 24.733725. Means over patches containing ink: 56.117439 / 45.767132 / 46.761433. The native global readout in the same run reproduces v22 mAP; maximum feature differences from the original cache are below 1e-6. The negative result concerns this pooled patch-to-text adaptation, not all dense retrieval approaches. Evidence: public-maskclip-v22, archive 69e93836a92029888d64095a7e863a088081616c48db5ba0472b2388da1178c4.

## Query-selected part captions

WordNet part meronyms supply up to 1, 4, or 8 public clauses per selected concept. A sketch independently selects one clause for each noun hypothesis; the corresponding target sentences are scored jointly against the gallery. No prompt averages or true category names are supplied. This replaces generic descriptors and target alias maximization, so a zero-part control is included.

Zero parts: 85.249641 / 77.752373 / 81.521454. One part: 85.147034 / 77.700050 / 81.448990. Four parts: 85.122459 / 77.635422 / 81.404472. Eight parts: 85.126945 / 77.668816 / 81.360069. Adding parts is consistently worse than the matched zero-part control. No improvement is retained. Two initial runs failed on metadata keys for Ext1; the complete third run is authoritative. Evidence: public-part-caption-v22-v3, archive 6f5fa36b1a847b8ad709f1c0e01ee8a537e078c7e1f7351202c71810b92246c2.

Public source: https://www.mmlab-ntu.com/project/maskclip/index.html and https://github.com/chongzhou96/MaskCLIP. All source sentences and per-query AP arrays are preserved in the corresponding remote-snapshot directories. The research goal remains active.
