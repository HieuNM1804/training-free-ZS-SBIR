Fixed CLIP text-query baseline: text601_k8_sum

Configuration: 601 original public Open Images concepts; k=8; direct unweighted sum of the selected text embeddings; no softmax, no beta multiplier and no division by k; no WordNet; no final sketch residual. The existing text-derived transport branch remains: 0.9 summed text embeddings + 0.1 rank-128 transport, then output geometry and unit normalization. Gallery features remain original frozen CLIP ViT-B/32 image embeddings. There are no photo-to-vocabulary scores, gradients, learned model weights, augmentation or prompt ensembles.

This baseline was selected by the user after inspecting unseen benchmark results. Its per-query inference is independent and its encoder is frozen. Do not describe its benchmark-selection history as untouched zero-shot validation.

Files
query.py: fixed query transformation; no k or beta search options.
predict.py: feature-to-query command and verified constant loading.
evaluate.py: full benchmark evaluation with the original KD-SBIR metric function.
constants.pt: frozen text-only numerical constants; hashes are in config.json.
raw-text-bank.pt and geometry.py: public text embeddings and geometry construction.
reference-results.json: full official-evaluator results for k=8 on all three splits.
config.json: selected configuration and asset hashes.

All numerical commands below are intended for offline Kaggle, not local Windows execution. Dependencies and checkpoint inputs must already be available in the offline environment. Tested versions are pinned in requirements.txt. No install or network access is attempted by the scripts.

Feature inference
python predict.py --sketch-features original-sketch-features.pt --output output/query-features.pt
Input is a float tensor of shape [number_of_sketches,512] produced by the original frozen CLIP ViT-B/32 image encoder. Output is a unit-normalized float tensor with the same shape. Rank untouched RGB features by torch.nn.functional.cosine_similarity(query.unsqueeze(0), gallery).

Benchmark replay
python evaluate.py --cache-root /kaggle/working/clip-rank --split sketchy_1 --output output/sketchy_1.json
Repeat for sketchy_2 and tuberlin. The cache root must contain the audited original-image shards, original-worker manifests, sketchy/classes.json, kd_eval.py and official/model.py plus official/data_config.py. original_data.py documents and validates that cache format. This command does not download a dataset. Its equality assertions confirm exact agreement with the archived full results.

Expected mAP: Sketchy Ext1 62.242204%; Sketchy Ext2 mAP@200 67.429018%; TU-Berlin 62.640214%. Precision uses P@100 on Ext1/TU and P@200 on Ext2. Evaluation protocol: https://github.com/HieuNM1804/KD-SBIR . CLIP checkpoint files and benchmark images are not distributed in this branch.

Original image encoding
python encode_images.py --paths-json sketch-paths.json --checkpoint /kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt --output output/sketch-features.pt
Use the same command with photo paths for gallery features. paths-json is a JSON array of absolute image paths. Preprocessing matches the caches used for these reported results: convert RGB, resize directly to 224x224 with bilinear resampling, and apply CLIP channel normalization. There is no crop, flip or augmentation. The command checks the complete frozen parameter hash and saves the ordered paths next to the feature tensor.

The text sum is not unit-normalized before mixing with transport. Only the output after mixing and output geometry is normalized. This preserves the exact sum ablation selected by the user. constants.pt contains text geometry; construction.json records its historical construction and is not the active inference configuration. Use config.json for the selected k and aggregation. The earlier k4 softmax baseline remains available on branch baseline/clip-text601-k4-beta1.
