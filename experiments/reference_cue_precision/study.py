"""Test if the covariance of distractor scores explains redundant lexical, B1 and visual evidence."""

import argparse
from collections import defaultdict
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from experiments.lexical_rank_calibration import common as data
from tf_sbir import reference_cue_precision as method, single_noun


TYPES = ("gls", "ideal", "equal", "two_groups")


def sources():
    return data.sources(Path(__file__), Path(method.__file__))


def select():
    files = [data.OUT / f"pilot-{s}.json" for s in data.SPLITS]
    rows = [data.evaluate.read(f) for f in files]
    assert all(r["sources"] == sources() for r in rows)
    means = {n: np.mean([r["scores"][n] for r in rows], axis=0).tolist() for n in rows[0]["scores"]}
    selected = {m: max((f"{t}/{m}" for t in ("original", "soft")), key=lambda n: tuple(means[n])) for m in TYPES}
    primary = max((selected["gls"], selected["ideal"]), key=lambda n: tuple(means[n]))
    data.encode.write_json(data.OUT / "shortlist.json", {"selected": selected, "means": means, "primary": primary,
                           "sources": sources(), "pilot_sha256": [data.encode.sha(f) for f in files]})
    print(selected, primary, flush=True)


def features(split, phase):
    q, g, qp, ql, gl, paths, classes, cov, idx, meta, err, _ = data.prepare(split, phase)
    bank = torch.load(data.base.REF / "anchors.pt", mmap=True, weights_only=True)
    m = single_noun.NounMatch(data.ROOT / "baselines/text601_k8_sum", bank)
    a = m.read(bank["native"].cuda(), bank["patch"].cuda(), "photo", 601, 10)
    return q, g, qp, a, ql, gl, classes, cov, idx, meta, err


def batch(q, g, qp, a, sl):
    ba, va = q["b1_dual"][sl] @ a["h"].T, q["v"][sl] @ a["v"].T
    bg, vg = q["b1_dual"][sl] @ g["h"].T, q["v"][sl] @ g["v"].T
    matrices, weights = {}, {}
    for name, p in (("original", qp[sl]), ("soft", F.normalize(qp[sl].sqrt(), p=1, dim=1))):
        aw, gw = p @ a["p"].T, p @ g["p"].T
        ra = torch.stack((aw.clamp_min(1e-35).log(), ba, va), dim=1)
        ga = torch.stack((gw.clamp_min(1e-35).log(), bg, vg), dim=1)
        out, w, wi = method.scores(ra, ga, p.square().sum(1).log())
        weights[name] = w
        weights[name + "_ideal"] = wi
        for tag, s in out.items():
            matrices[name + "/" + tag] = method.bounded(s)
        matrices[name + "/product"] = gw * (bg + vg) / 2
    return matrices, weights


@torch.inference_mode()
def run(split, phase):
    data.setup()
    start = time.monotonic()
    q, g, qp, a, ql, gl, classes, cov, idx, meta, err = features(split, phase)
    lock = data.evaluate.read(data.OUT / "shortlist.json") if phase == "full" else None
    if lock:
        assert lock["sources"] == sources()
    hist, mass = defaultdict(list), defaultdict(list)
    for i in range(0, len(ql), 48):
        sl = slice(i, i + 48)
        mats, w = batch(q, g, qp, a, sl)
        for n, v in mats.items():
            if not lock and n.rsplit("/", 1)[1] not in (*TYPES, "product"):
                continue
            hist[n].append(data.metric(v, ql[sl], gl, split, canonical=i % 3072 == 0))
        for n, x in w.items():
            mass[n].append(x.cpu())
        if i % 3072 == 0:
            print(split, phase, i, flush=True)
    arr = {n: torch.cat(v).numpy()[:, 0] for n, v in hist.items()}
    extra = {"weight/" + n: torch.cat(v).numpy() for n, v in mass.items()}
    ci = {}
    if lock:
        n = lock["primary"]
        t = n.split("/")[0]
        for k in ("shuffled", "equal", "two_groups", "product"):
            ci[t + "/" + k] = data.base.ci(arr[n], arr[t + "/" + k], ql.numpy())
    data.save(phase, split, hist, ql, gl, idx, classes, cov, meta, sources(),
              {"phase": phase, "primary": lock["primary"] if lock else None, "b1_replay_error": err,
               "mean_weights": {n: a.mean(0, dtype=np.float64).tolist() for n, a in extra.items()},
               "paired_95ci": ci, "seconds": time.monotonic() - start}, extra)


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
