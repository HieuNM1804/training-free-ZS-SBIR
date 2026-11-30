# PI-resize transfer: negative retrieval result

This is a low-novelty transfer of the FlexiViT patch-resizing operator, not a trained FlexiViT model or a new method. All numerical work ran on offline Kaggle with the frozen OpenAI CLIP B/32 checkpoint and no gradients or training.

| Fixed 256-query pilot, complete galleries | Ext-1 | Ext-2 mAP@200 | TU |
|---|---:|---:|---:|
| Cached semantic | 73.250 | 73.873 | 73.577 |
| Native functional forward | 73.250 | 73.873 | 73.577 |
| Enlarged 448 image, native patch32 | 53.271 | 47.970 | 52.339 |
| Original 224 image, PI patch16 | 54.431 | 51.893 | 49.541 |
| Original 224 image, linear patch16 | 46.302 | 49.194 | 46.842 |

PI-resize changes mAP by -18.818/-21.979/-24.035 points relative to the cached baseline. The fixed transfer is rejected. This does not refute FlexiViT's trained models or establish whether information was lost before the supplied 224-pixel sketches were created. No full-query confirmation or patch-size search follows.

For this exact half-resolution bilinear operator, PI weights equal the sum over each original two-by-two kernel block, and equal four times ordinary bilinear-resized weights. Both identities hold exactly in the fixture. Block-constant patch tokens match the native projection within 3.553e-15. Native custom forward matches the model exactly; cached feature replay is within 1.312e-6. These checks validate the transfer implementation, not its usefulness.

Cached AP replay is exact. Native mean AP differs by at most .000722 points, with a largest per-query AP difference of .0018541 on Ext-2; the numerical rank sensitivity is retained explicitly. Independent metric checks agree within 2.385e-7. Model parameter hashes are unchanged. All original/flip conditions, per-query metrics, checks and logs are archived; large feature tensors remain on Kaggle with hashes.

[Protocol](PATCH_PROJECTION_PROTOCOL.md) · [Verification](results/patch-projection/remote-snapshot/verification.json). Archive SHA-256: `aa3017d504898d12fd51642779b8723caa775c4b4241f888d3cd7b7395492738`. Primary implementation reference: [FlexiViT](https://github.com/google-research/big_vision/blob/main/big_vision/models/proj/flexi/vit.py).
