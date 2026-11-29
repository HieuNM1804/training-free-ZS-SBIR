# Token-grid identification: diagnostic only

The question is whether the native 7 by 7 patch grid hides useful sketch evidence. This is a diagnostic of standard positional interpolation, not a novel method or a FlexiViT reproduction. FlexiViT explicitly trains for variable patch sizes; its results do not justify assuming this frozen CLIP will generalize across resolutions.

Keep the OpenAI ViT-B/32 checkpoint and 32 by 32 convolution kernel. At inference, interpolate the spatial positional embedding from its native 7 by 7 grid to 10 by 10 or 14 by 14. Do not mutate the stored parameter. Run the same transformer and projection on images sized 224, 320 and 448. No edge extraction, filtering, crop selection, gradients, optimizer or additional model.

For each larger input, compare a direct resize of the original image with resizing through 224 first. The latter has the same token count and positional grid but cannot restore discarded raster detail. This separates additional raster information from changed tokenization, while still allowing an interaction between these factors. It does not prove that a failure at high resolution excludes every possible finer-token method.

Use the established 768-query seed-42 pilots and full original galleries. Compute sketch probabilities by averaging original and reflected views; leave cached gallery features and text banks unchanged. Use the canonical KD ranking evaluator. All numerical work runs in Kaggle offline, one split per T4, float32 with TF32 disabled. Retain exact native-forward and before/after parameter-digest checks. Labels enter evaluation only.

Proceed only if a shared configuration improves both splits with sufficient magnitude to justify additional investigation. No TU-Berlin run is planned for a negative pilot. This control is low novelty by construction and must not be promoted as a contribution merely because input resolution changes a score.

Sources: [FlexiViT, CVPR 2023](https://openaccess.thecvf.com/content/CVPR2023/html/Beyer_FlexiViT_One_Model_for_All_Patch_Sizes_CVPR_2023_paper.html); [original CLIP](https://arxiv.org/abs/2103.00020). No FlexiViT checkpoint or training procedure is used.
