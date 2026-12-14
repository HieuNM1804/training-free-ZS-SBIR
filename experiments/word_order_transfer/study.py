"""Is lexical damage caused by the leading noun, the rest of the ranking or the mass profile?"""

import argparse
from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np
import torch

from experiments.cls_redistribution_control import study as ar
from tf_sbir.text_visual_fusion import TextQuery
from tf_sbir import word_order_transfer as model

data = ar.data
BRANCH = "research/word-order-transfer"
PLAN = ("Pilot only. No model selection. For native versus fixed-Q redistributed CLS, exchange "
        "the top noun, residual order and sorted probability vector independently on each side. "
        "Hold B1 native throughout. Estimate contributions averaged over 720 orders. A decline "
        "with native word positions implicates mass alone. A decline with native masses implicates "
        "word identity/order. Check the subgroup with an unchanged top sketch word, and include "
        "the one-sided entropy control of arXiv:2608.05945. No labels in any intervention.")
PROBES = ("word", "joint")


def sources():
    return {**ar.sources(), **ar.earlier.pilot.common.sources(Path(__file__), Path(model.__file__))}


def tables(x, words):
    logits = 100*(x @ words.T)
    views = model.exchange(logits)
    anchor, new = views[0, 0, 0], views[1, 1, 1]
    equal_top = logits[0].argmax(-1) == logits[1].argmax(-1)
    restored, scale, error = model.restore_entropy(*logits)
    assert error.max() < 1e-8
    assert torch.equal(logits[1].argmax(-1), restored.argmax(-1))
    assert torch.equal(views[0, 1, 1][equal_top], new[equal_top])
    assert torch.equal(views[1, 0, 0][equal_top], anchor[equal_top])
    for (a, b, c), view in views.items():
        assert torch.equal(view.sort(dim=1).values, views[c, c, c].sort(dim=1).values)
    rank = torch.argsort(logits, dim=-1, descending=True, stable=True)
    flip = rank[:, :, :2].diff(dim=0).squeeze(0).ne(0)
    stats = torch.cat([model.entropy(logits[0]), model.entropy(logits[1]), equal_top[:, None],
                       scale, error, flip[:, 1:2]], 1)
    return views, restored, stats.cpu().numpy()


@torch.inference_mode()
def run(split, commit):
    data.setup()
    q, g, ql, gl, paths, classes, coverage = data.evaluate.load_split(data.base.CACHE, split)
    reader = ar.earlier.pilot.common.capture.reader()
    ids = ar.earlier.probe.pilot(paths["sketch"])
    src = ar.earlier.pilot.origin.previous.original.match(paths, ql, gl)[ids]
    query = TextQuery(data.ROOT / "baselines/text601_k8_sum/constants.pt")
    words = data.word_banks()
    rows = [paths["sketch"][i] for i in ids]+paths["photo"]
    blocks = []
    for i, batch in enumerate(ar.earlier.batches(rows)):
        _, seq = ar.earlier.model.trace(reader, batch)
        v, err = ar.model.outputs(reader, seq)
        assert err < 1e-5
        blocks.append(v[[0, 3]])
        if i % 96 == 0:
            print("features", i, flush=True)
    x = torch.cat(blocks, 1)
    n = len(ids)
    assert x.shape == (2, len(rows), 512) and torch.isfinite(x).all()
    assert not any(p.requires_grad or p.grad is not None for p in reader.visual.parameters())
    replay = float((x[0]-torch.cat((q["native"][ids], g["native"]))).abs().max())
    assert replay < 1e-4
    arrays = dict(class_id=ql[ids].numpy(), query_index=ids, source_id=src.cpu().numpy())
    sketch, calibrated_q, arrays["sketch"] = tables(x[:, :n], words["source"])
    photo, calibrated_g, arrays["photo"] = tables(x[:, n:], words["target"])
    text = data.base.historical()(query, x[0, :n], 601, 30)
    pairs = {"".join(map(str, a+b)): (sketch[a], photo[b])
             for a, b in product(model.CORNERS, repeat=2)}
    pairs.update(entropy=(calibrated_q, calibrated_g),
                 entropy_sketch=(calibrated_q, photo[0, 0, 0]),
                 entropy_photo=(sketch[0, 0, 0], calibrated_g))
    hist, results = defaultdict(list), {}
    for i in range(0, n, 64):
        sl = slice(i, i+64)
        t = text[sl] @ x[0, n:].T
        for key, (u, v) in pairs.items():
            w = u[sl] @ v.T
            for tag, score in zip(PROBES, (w, w*t), strict=True):
                ap = data.metric(score, ql[ids[sl]], gl, split, canonical=i == 0)
                diag = ar.earlier.pilot.origin.rows(score, src[sl], ql[ids[sl]].cuda(), gl.cuda()).cpu()
                hist[f"{tag}_{key}"].append(torch.cat((ap, diag), 1))
        print("evaluated", min(i+64, n), flush=True)
    for key, parts in hist.items():
        z = arrays[key] = torch.cat(parts).numpy()
        results[key] = ar.primary.summarize(z)
        if key.split("_")[1] in ("000000", "111111", "001001", "110110", "entropy"):
            print(key, results[key], flush=True)
    path = data.OUT / f"order-{split}.npz"
    np.savez_compressed(path, **arrays)
    data.encode.write_json(path.with_suffix(".json"), dict(
        split=split, classes=classes, queries=len(ql), photos=len(gl), coverage=coverage,
        device=torch.cuda.get_device_name(), seed=42, anchors=0, commit=commit, branch=BRANCH,
        sources=sources(), plan=PLAN, results=results, pilot=n, replay=replay, k=601, beta=30,
        axes=model.AXES, stats=("entropy_native", "entropy_new", "same_first", "inverse_temperature",
                               "entropy_error", "changed_second"),
        columns=("AP", "P", *ar.earlier.pilot.origin.SINGLES), npz_sha256=data.encode.sha(path)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=("sketchy_1", "sketchy_2"))
    parser.add_argument("commit")
    args = parser.parse_args()
    run(args.split, args.commit)
