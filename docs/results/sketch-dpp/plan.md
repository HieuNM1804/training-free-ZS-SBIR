# Single-image Z pilot

Use the original `role_zsingle.text_bank` and unit CLS from `native18.pt`. Supply float32 tensors on the same device. After replay setup use `role_energyclamp.assess(diverse.score_blocks(q,g,T,mode))` for each `mode` in `diverse.MODES`. No gallery statistics. Run `python check.py` for a CPU check.

If multiple nearby token IDs absorb the sketch posterior, an unrelated photo can match that cluster. On the sketch only, draw an unordered pair with mass proportional to p_i p_j (1 - cos(i,j)^2), then marginalize one uniformly chosen member. Dot with the unchanged photo posterior. Unlike distinct_pair, no shared pair is required. The 2-DPP may harm confident correct predictions because one word gets at most half the mass. Reject unless gain over Z reaches 1.5 mAP@all points with positive paired class bootstrap lower bound and both ID-only and shuffled geometry controls beaten. Report mAP@200 too. Use 5000 class resamples, seed 42.

Sources

- CLIP https://proceedings.mlr.press/v139/radford21a.html
- Fixed-size DPP https://icml.cc/2011/papers/611_icmlpaper.pdf
- Positive-pair kernel https://arxiv.org/abs/2210.01883
