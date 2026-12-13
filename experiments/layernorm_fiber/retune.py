"""Ablate B1 posterior support and scale after the fixed carrier intervention."""

import argparse
from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.layernorm_fiber import common, confirm
from experiments.lexical_rank_calibration.transport import confidence
from tf_sbir import single_noun

data = common.data
LEXICAL = [(601, 5), (601, 10), (601, 20), (32, 10)]
TEXT = [(601, 10), (601, 30), (32, 10), (32, 30), (16, 30)]
REFERENCE = "601/10/601/30"


def sources():
    return {**confirm.sources(), **common.sources(Path(__file__), data.ROOT / "experiments/lexical_rank_calibration/transport.py")}


def tag(lexical, text):
    return "/".join(map(str, lexical + text))


def select():
    files = [data.OUT / f"retune-pilot-{s}.json" for s in data.SPLITS]
    runs = list(map(data.evaluate.read, files))
    assert all(r["sources"] == sources() for r in runs)
    ave = {k: np.mean([r["scores"][k] for r in runs], axis=0).tolist() for k in runs[0]["scores"]}
    best = max((tag(l, t) for l, t in product(LEXICAL, TEXT)), key=lambda k: tuple(ave[k]))
    data.encode.write_json(data.OUT / "retune-plan.json", dict(means=ave, primary=best,
                           inputs=[data.encode.sha(f) for f in files], sources=sources()))
    print(best, ave[best], ave[REFERENCE], flush=True)


@torch.inference_mode()
def run(split, phase):
    data.setup()
    q, g, ql, gl, paths, cls, coverage, idx, meta, err, cov = common.prepare(split, phase)
    model = single_noun.NounMatch(data.ROOT / "baselines/text601_k8_sum", common.capture.reference()[0])
    fiber = confirm.model.Fiber(common.capture.reader())
    words = data.word_banks()
    pq = confirm.corrected(q, words["source"], fiber, .5)
    pg = confirm.corrected(g, words["target"], fiber, 1.)
    lex = {}
    for k, beta in LEXICAL:
        new = model.prior(q["u"], k, beta).float()
        factor = (new / q["b1_p"].clamp_min(1e-35)).sqrt()
        lex[k, beta] = F.normalize(pq * factor, p=1, dim=1)
    assert (lex[601, 10] - pq).abs().max() < 1e-5
    lex[601, 10] = pq
    texts = {key: F.normalize(model.prior(q["u"], *key).float() @ model.dual_atoms) for key in TEXT}
    assert (texts[601, 30] - q["t"]).abs().max() < 1e-5
    texts[601, 30] = q["t"]
    primary = None
    settings = list(product(LEXICAL, TEXT))
    if phase == "full":
        lock = data.evaluate.read(data.OUT / "retune-plan.json")
        assert lock["sources"] == sources()
        primary = lock["primary"]
        k, beta, t, scale = map(int, primary.split("/"))
        settings = list(dict.fromkeys(product([(601, 10), (k, beta)], [(601, 30), (t, scale)])))
    controls = {kind: (confidence(q["lex"], pq, kind), confidence(g["lex"], pg, kind))
                for kind in ("confidence", "identity")}
    hist = defaultdict(list)
    for i in range(0, len(ql), 64):
        sl = slice(i, i + 64)
        b, v, original, like = common.similarities(q, g, cov, sl)
        geom = (b + v) / 2 * like
        def put(key, score):
            hist[key].append(data.metric(score, ql[sl], gl, split, canonical=i % 4096 == 0))
        put("base", original * geom)
        for name, (left, right) in controls.items():
            put(name, (left[sl] @ right.T) * geom)
        for l, t in settings:
            cosine = texts[t][sl] @ g["h"].T
            p = lex[l][sl] @ pg.T
            put(tag(l, t), p * (((cosine + v) / 2) * like))
        if i % 4096 == 0:
            print(split, phase, i, flush=True)
    a = {k: torch.cat(v).numpy()[:, 0] for k, v in hist.items()}
    ci = {k: data.base.ci(a[primary or REFERENCE], a[k], ql.numpy()) for k in a}
    data.save("retune-" + phase, split, hist, ql, gl, idx, cls, coverage, meta, sources(),
              dict(phase=phase, primary=primary, reference=REFERENCE, paired_ci=ci, b1_replay=err))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=(*data.SPLITS, "select"))
    p.add_argument("--phase", choices=("pilot", "full"), default="pilot")
    args = p.parse_args()
    if args.action == "select":
        select()
    else:
        run(args.action, args.phase)
