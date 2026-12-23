"""Counterfactual prompt response on fixed seen photographs and word-specific detector calibration."""

import argparse
from collections import defaultdict
from itertools import product
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from experiments.lexical_rank_calibration import common as data
from tf_sbir import noun_response_transport as model


FAMILIES = {"drawing_to_photo": ("target", None), "photo_to_drawing": (None, "source"),
            "common_query": ("common", None), "common_photo": (None, "common"), "common_both": ("common", "common")}
MODES = ("location", "affine", "quantile")
TEMPERATURES = ("original", "soft_query")


def sources():
    return data.sources(Path(__file__), Path(model.__file__))


def select():
    files = [data.OUT / f"transport-pilot-{s}.json" for s in data.SPLITS]
    runs = [data.evaluate.read(f) for f in files]
    assert all(v["sources"] == sources() for v in runs)
    means = {n: np.mean([v["scores"][n] for v in runs], axis=0).tolist() for n in runs[0]["scores"]}
    fits = {f: max((n for n in means if n.startswith(f + "/")), key=lambda n: tuple(means[n])) for f in FAMILIES}
    best = max(fits.values(), key=lambda n: tuple(means[n]))
    data.encode.write_json(data.OUT / "transport-shortlist.json", {"sources": sources(), "choices": fits,
                           "primary": best, "means": means, "pilot_sha256": [data.encode.sha(f) for f in files]})
    print(fits, best, flush=True)


def confidence(original, corrected, kind):
    a, ai = original.sort(dim=1, descending=True, stable=True)
    b, bi = corrected.sort(dim=1, descending=True, stable=True)
    if kind == "identity":
        return data.ranks_with_weights(bi, a)
    if kind == "confidence":
        return data.ranks_with_weights(ai, b)
    raise ValueError(kind)


def profile_check(images, words, bank):
    errors = {}
    for role, text in words.items():
        x = model.centered_response(images[::64], text)
        errors[role] = float((model.transfer(x, bank[role], bank[role], "quantile") - x).abs().max())
        assert errors[role] < 2e-5
    return errors


@torch.inference_mode()
def run(split, phase):
    data.setup()
    start = time.monotonic()
    q, g, qp, ql, gl, paths, classes, coverage, idx, meta, err, _ = data.prepare(split, phase)
    words = data.word_banks()
    anchor = torch.load(data.base.REF / "anchors.pt", weights_only=True, mmap=True)["native"].cuda()
    bank = model.reference(anchor, words)
    assert len(anchor) == meta["rows"] == 4096
    errors = profile_check(anchor, words, bank)
    # Reproduce the original bank GEMM shapes, including the last partial batch on each split.
    qraw = torch.cat([model.centered_response(x, words["source"]) for x in q["u"].split(128)])
    graw = torch.cat([model.centered_response(x, words["target"]) for x in g["u"].split(128)])
    replay = float((graw.softmax(1) - g["p"]).abs().max())
    assert replay < 1e-5
    primary = None
    if phase == "pilot":
        candidates = ["/".join(p) for p in product(FAMILIES, MODES, TEMPERATURES)]
    else:
        lock = data.evaluate.read(data.OUT / "transport-shortlist.json")
        assert lock["sources"] == sources()
        primary = lock["primary"]
        candidates = list(lock["choices"].values())
    qtables, gtables = {"native": qp}, {"native": g["p"]}
    specs = {"observed": ("native", "native", "original"), "soft/query": ("native", "native", "soft_query")}
    for name in candidates:
        family, mode, temp = name.split("/")
        for ctrl in (("actual", "misplaced", "identity", "confidence") if name == primary else ("actual",)):
            keys = []
            for dest, role, p, raw, cache in zip(FAMILIES[family], ("source", "target"), (qp, g["p"]),
                                                   (qraw, graw), (qtables, gtables), strict=True):
                if dest is None:
                    keys.append("native")
                    continue
                key = (dest, mode, ctrl)
                if key not in cache:
                    out = model.read(p, raw, bank, role, dest, mode, misplaced=ctrl == "misplaced")
                    cache[key] = confidence(p, out, ctrl) if ctrl in ("identity", "confidence") else out
                keys.append(key)
            specs[name if ctrl == "actual" else name + "/" + ctrl] = (*keys, temp)
    # The paired source is accessed only to audit top-word recovery after all score features are fixed.
    source, _, _ = data.source_photos(paths, g["p"])
    donor = source[idx].argmax(1)
    diagnostic = {}
    for key, feature in qtables.items():
        ranks = 1 + (feature > feature.gather(1, donor[:, None])).sum(1)
        diagnostic[str(key)] = {str(k): float((ranks <= k).float().mean()) for k in (1, 4, 8, 16, 32)}
    metrics = defaultdict(list)
    print(split, phase, "features ready", round(time.monotonic() - start, 1), flush=True)
    for i in range(0, len(ql), 64):
        sl = slice(i, i + 64)
        geom = .5 * (q["b1_dual"][sl] @ g["h"].T + q["v"][sl] @ g["v"].T)
        for name, (qkey, gkey, temp) in specs.items():
            p = qtables[qkey][sl]
            if temp == "soft_query":
                p = F.normalize(p.sqrt(), p=1, dim=1)
            score = (p @ gtables[gkey].T) * geom
            metrics[name].append(data.metric(score, ql[sl], gl, split, canonical=i % 4096 == 0))
        if i % 4096 == 0:
            print(split, phase, i, flush=True)
    ci = {}
    if primary:
        arr = {n: torch.cat(v).numpy()[:, 0] for n, v in metrics.items()}
        for other in ("observed", "soft/query", *(primary + "/" + n for n in ("misplaced", "identity", "confidence"))):
            ci[other] = data.base.ci(arr[primary], arr[other], ql.numpy())
    data.save("transport-" + phase, split, metrics, ql, gl, idx, classes, coverage, meta, sources(),
              {"phase": phase, "choices": candidates, "primary": primary, "b1_replay_error": err,
               "identity_transport_error": errors, "photo_replay_error": replay, "source_top_recovery": diagnostic,
               "paired_95ci": ci, "seconds": time.monotonic() - start})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--shortlist", action="store_true")
    parser.add_argument("--split", choices=data.SPLITS)
    parser.add_argument("--phase", choices=("pilot", "full"), default="pilot")
    args = parser.parse_args()
    if args.shortlist:
        select()
    else:
        run(args.split, args.phase)
