# Prompt choice does not eliminate conditional emission mismatch

This label-assisted diagnostic uses all cached samples to construct fixed equal-size class halves. It reports word-histogram divergence, not retrieval accuracy. All arithmetic ran on offline Kaggle without training, gradients or new checkpoints.

| Sketch/photo prompt banks | Ext1 median JS | Ext2 median JS | TU median JS |
|---|---:|---:|---:|
| Drawing / drawing | 0.1779 | 0.2037 | 0.1984 |
| Drawing / photo | 0.1935 | 0.2299 | 0.2122 |
| Photo / drawing | 0.2164 | 0.2545 | 0.2192 |
| Photo / photo | 0.2343 | 0.2359 | 0.2452 |

Every condition has a positive class-bootstrap interval for mean cross-domain JS minus the mean within-domain JS. Drawing/drawing has positive excess in 25/25, 21/21 and 29/30 classes. Thus using different prompt banks is not sufficient to explain the measured domain mismatch. Drawing/drawing has the smallest median cross-domain divergence here, but that is not evidence that it improves retrieval; no retrieval run or prompt selection follows this diagnostic.

Changing only the bank changes the top word for 33.10/38.41/33.66% of sketches and 19.33/19.05/23.29% of photos. Median prompt-induced JS on identical samples is 0.0928/0.1181/0.1326 for sketches and 0.0384/0.0275/0.0718 for photos. These are observed interventions on the readout, not a decomposition of all nonlinear image/prompt interactions.

Independent entropy arithmetic matches SciPy JS within 8.33e-16. The preceding balanced drawing/photo audit replays within 8.33e-16. The bootstrap resamples classes conditional on one fixed seed137 image split. No new method is selected from these results.

[Protocol](PROMPT_EMISSION_PROTOCOL.md) · [Verification](results/prompt-emission/remote-snapshot/verification.json). Archive SHA-256: `ec78458e538d62942e002438cdb2ddafe07f609477b6c2739e8ccae1cbad2c23`. Sources, count matrices, comparisons and confidence intervals are preserved.
