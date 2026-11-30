# Paired generative readers: diagnostic closed

This is a low-novelty diagnostic using an additional pretrained Florence-2 model. It is not a proposed contribution. All numerical work ran on offline Kaggle without gradients, training or fitted parameters. After the user's question about Florence, further development of this direction stops; the active research returns to mechanisms in frozen CLIP.

| Fixed 128 sketches, 256 sampled gallery photos | Ext-1 | Ext-2 mAP@200 | TU |
|---|---:|---:|---:|
| CLIP sketch / CLIP photo | 73.300 | 72.155 | 76.297 |
| Florence sketch / CLIP photo | 75.722 | 68.264 | 75.042 |
| CLIP sketch / Florence photo | 71.749 | 69.566 | 76.959 |
| Florence sketch / Florence photo | 78.264 | 69.979 | 76.492 |

These are subset diagnostics, not standard full-gallery benchmark results. No selected query lacks a positive gallery image. Replacing both readers changes mAP by +4.964 / -2.176 / +.195 points; it does not resolve the cross-benchmark inconsistency. Class-bootstrap intervals for the factorial interaction contain zero in every benchmark: [-1.074,9.577], [-2.009,15.769], [-2.334,4.266]. Cross-domain class-macro AUROC changes from .9537/.9489/.9742 to .9649/.9305/.9572. The TU ranking gain therefore does not indicate a consistent representation improvement either.

Model loading, parameter fingerprints, encoder-state caching, candidate scoring, identity order, independent AP evaluation and saved-statistic replay passed. Both extraction workers are terminal; the remaining evaluation PID was a terminal zombie when inspected. No Florence work remains active. Retained files document a rejected control, not a new baseline or a paper contribution.

[Protocol](GENERATIVE_DOMAIN_PROTOCOL.md) · [Verification](results/generative-domain/remote-snapshot/verification.json). Archive SHA-256: `ba7eccdd9086febd50b2fd06af88ec1934bd3fb98950c8758c5a2cd66adeb211`.
