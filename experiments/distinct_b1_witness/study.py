"""Retune only B1 k and beta and compare reusing a lexical noun to conditioning on its exclusion."""

import argparse
from collections import defaultdict
from itertools import product
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from experiments.depiction_cross_moments import gaussian
from experiments.lexical_rank_calibration import common as data
from tf_sbir import distinct_b1_witness as model
from tf_sbir.single_noun import geometry
from tf_sbir.text_visual_fusion import TextQuery


MODES = ("independent", "omit", "orthogonal")
GRID = tuple(product((8, 32, 601), (10, 30, 60)))


def sources():
    return {**gaussian.sources(), **data.sources(Path(__file__), Path(model.__file__))}


def select():
    files = [data.OUT / f"pilot-{s}.json" for s in data.SPLITS]
    runs = [data.evaluate.read(f) for f in files]
    assert all(r["sources"] == sources() for r in runs)
    means = {n: np.mean([r["scores"][n] for r in runs], axis=0).tolist() for n in runs[0]["scores"]}
    by = {m: max((n for n in means if n.startswith(m + "/")), key=lambda n: tuple(means[n])) for m in MODES}
    primary = max(by.values(), key=lambda n: tuple(means[n]))
    data.encode.write_json(data.OUT / "shortlist.json", {"sources": sources(), "means": means, "selected": by,
                           "primary": primary, "inputs": [data.encode.sha(f) for f in files]})
    print(by, primary, flush=True)


def data_for(split, phase):
    q, g, qp, ql, gl, paths, classes, cov, idx, meta, err, _ = data.prepare(split, phase)
    text = TextQuery(data.ROOT / "baselines/text601_k8_sum/constants.pt")
    state = F.normalize(q["u"].double(), dim=1)
    for axes in (text.domain, text.common):
        state = F.normalize(state - (state @ axes) @ axes.T, dim=1)
    logits = F.normalize((state @ text.input_basis) * text.input_scale, dim=1) @ text.atoms.T
    mem = torch.load(data.base.REF / "anchors.pt", mmap=True, weights_only=True)
    _, _, dual = geometry(mem["native"])
    atoms = text.output_atoms.float() @ dual
    lex = F.normalize((qp * q["b1_p"]).sqrt(), p=1, dim=1)
    allpaths = [paths["sketch"][j] for j in idx] + paths["photo"]
    reps = gaussian.archive(allpaths, split, "mean", False, meta["bank_sha256"])["joint"]
    return q, g, lex, logits, atoms, reps, ql, gl, classes, cov, idx, meta, err


def make_batch(q, g, lex, logits, atoms, cov, sl, nq, plans, controls):
    w = lex[sl] @ g["p"].T
    pv = w * (q["v"][sl] @ g["v"].T)
    cv, iv, ld = cov
    lf = (-gaussian.divergence(iv[:nq][sl], ld[:nq][sl], cv[nq:], ld[nq:])).exp()
    out = {"visual": pv, "words": w, "previous": .5 * (w * (q["b1_dual"][sl] @ g["h"].T) + pv)}
    maxerr = 0.
    for (k, b), modes in plans.items():
        r = model.components(logits[sl], k, b, atoms)
        for mode in modes:
            tag = f"{mode}/{k}/{b}"
            joint = model.lexical_text(lex[sl], g["p"], g["h"], g["one_dual"], r, mode)
            out[tag] = .5 * (joint + pv)
            out[tag + "/density"] = out[tag] * lf
            if controls and mode != "independent":
                out[tag + "/wrong"] = .5 * (model.lexical_text(lex[sl], g["p"], g["h"], g["one_dual"], r, mode, True) + pv)
                out[tag + "/text"] = joint
            if sl.start == 0:
                rx = (r[0][:2], r[1][:2], r[2][:2], r[3][:2], r[4])
                direct = model.explicit(lex[sl][:2], g["p"][:8], g["h"][:8], atoms, rx, mode)
                maxerr = max(maxerr, float((joint[:2, :8] - direct).abs().max()))
    assert maxerr < 1e-5
    return out, maxerr


@torch.inference_mode()
def run(split, phase):
    data.setup()
    start = time.monotonic()
    q, g, lex, logits, atoms, reps, ql, gl, classes, cov, idx, meta, err = data_for(split, phase)
    lock = None
    if phase == "pilot":
        plans = {pair: MODES for pair in GRID}
    else:
        lock = data.evaluate.read(data.OUT / "shortlist.json")
        assert lock["sources"] == sources()
        plans = defaultdict(set)
        for tag in lock["selected"].values():
            m, k, b, *_ = tag.split("/")
            plans[int(k), int(b)].update((m, "independent"))
        plans[601, 10].add("independent")
    hist = defaultdict(list)
    maximum = 0.
    for i in range(0, len(ql), 64):
        sl = slice(i, i + 64)
        batch, off = make_batch(q, g, lex, logits, atoms, reps, sl, len(ql), plans, lock is not None)
        maximum = max(maximum, off)
        for tag, x in batch.items():
            hist[tag].append(data.metric(x, ql[sl], gl, split, canonical=i % 4096 == 0))
        if i % 4096 == 0:
            print(split, phase, i, flush=True)
    ci = {}
    if lock:
        a = {n: torch.cat(v).numpy()[:, 0] for n, v in hist.items()}
        for mode in ("omit", "orthogonal"):
            n = lock["selected"][mode]
            plain = "/".join(n.split("/")[:3])
            ctrl = n.replace(mode + "/", "independent/", 1)
            for other in (ctrl, plain + "/wrong", "previous"):
                ci[n + "_vs_" + other] = data.base.ci(a[n], a[other], ql.numpy())
    data.save(phase, split, hist, ql, gl, idx, classes, cov, meta, sources(),
              {"phase": phase, "primary": lock["primary"] if lock else None, "paired_95ci": ci,
               "explicit_contraction_max_error": maximum, "b1_replay_error": err, "seconds": time.monotonic() - start})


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
