"""Test photo-only, sketch-only and bilateral calibration with matched entropy and rank controls."""

import argparse
from collections import defaultdict
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from experiments.lexical_rank_calibration import common as data
from tf_sbir import lexical_rank_calibration as model


SETTINGS = tuple(f"{s}_{k}" for s in ("mean", "location") for k in (16, 601))
SIDES = ("query", "photo", "both")


def sources():
    return data.sources(Path(__file__), Path(model.__file__))


def select():
    ins = [data.OUT / f"pilot-{s}.json" for s in data.SPLITS]
    runs = [data.evaluate.read(f) for f in ins]
    assert all(v["sources"] == sources() for v in runs)
    means = {side: {name: np.mean([v["scores"][side + "/" + name] for v in runs], axis=0).tolist() for name in SETTINGS}
             for side in SIDES}
    choices = {s: max(a, key=lambda n: tuple(a[n])) for s, a in means.items()}
    data.encode.write_json(data.OUT / "shortlist.json", {"sources": sources(), "means": means, "choices": choices,
                          "pilot_sha256": [data.encode.sha(f) for f in ins]})
    print(choices, flush=True)


def tables(paths, p, through, words, ref, settings, controls):
    out = {}
    for dst, part in data.patches(paths, through, ("mass", "directions", "variation")):
        u = part["directions"] * part["variation"][:, None, None]
        features = model.read(p[dst], u, part["mass"], words, ref, settings, controls)
        for n, v in features.items():
            if n not in out:
                out[n] = torch.empty_like(p)
            out[n][dst] = v
    return out


def alternative_gates(p, g):
    qp, gp = p.sqrt(), g.sqrt()
    qsoft, gsoft = F.normalize(qp, p=1, dim=1), F.normalize(gp, p=1, dim=1)
    qsharp, gsharp = F.normalize(p.square(), p=1, dim=1), F.normalize(g.square(), p=1, dim=1)
    return {"soft/query": qsoft @ g.T, "soft/photo": p @ gsoft.T, "soft/both": qsoft @ gsoft.T,
            "sharp/query": qsharp @ g.T, "sharp/photo": p @ gsharp.T, "sharp/both": qsharp @ gsharp.T,
            "probability_cosine": F.normalize(p) @ F.normalize(g).T, "hellinger": qp @ gp.T}


@torch.inference_mode()
def run(split, phase):
    data.setup()
    start = time.monotonic()
    choices = {}
    if phase == "full":
        lock = data.evaluate.read(data.OUT / "shortlist.json")
        assert lock["sources"] == sources()
        choices = lock["choices"]
    settings = SETTINGS if not choices else tuple(sorted(set(choices.values())))
    q, g, qp, ql, gl, paths, cls, cov, idx, meta, err, through = data.prepare(split, phase)
    words = data.word_banks()
    anchor = torch.load(data.base.REF / "anchors.pt", mmap=True, weights_only=True)["native"].cuda()
    assert len(anchor) == meta["rows"] == 4096
    ref = model.profile((100 * (anchor @ words["target"].T)).softmax(1))
    qf = tables([paths["sketch"][j] for j in idx], qp, through, words["source"], ref, settings, bool(choices))
    gf = tables(paths["photo"], g["p"], through, words["target"], ref, settings, bool(choices))
    print(split, phase, "independent representations ready", round(time.monotonic() - start, 1), flush=True)
    results = defaultdict(list)
    for i in range(0, len(ql), 64):
        sl = slice(i, i + 64)
        text = q["b1_dual"][sl] @ g["h"].T
        visual = q["v"][sl] @ g["v"].T
        geom = .5 * (text + visual)
        def record(name, w):
            results[name].append(data.metric(w * geom, ql[sl], gl, split, canonical=i % 4096 == 0))
        base = qp[sl] @ g["p"].T
        record("base", base)
        for side in SIDES:
            names = [*SETTINGS, "fixed_gap", "fixed_mass"] if phase == "pilot" else [
                choices[side], choices[side] + "_entropy", choices[side] + "_shuffled", "fixed_gap", "fixed_mass"]
            for name in names:
                qname = name if side in ("query", "both") else "native"
                gname = name if side in ("photo", "both") else "native"
                record(side + "/" + name, qf[qname][sl] @ gf[gname].T)
        for name, w in alternative_gates(qp[sl], g["p"]).items():
            record(name, w)
        if i % 4096 == 0:
            print(split, phase, i, flush=True)
    arr = {k: torch.cat(a).numpy() for k, a in results.items()}
    ci = {}
    for side, chosen in choices.items():
        key = side + "/" + chosen
        for ctrl in ("base", key + "_entropy", key + "_shuffled", side + "/fixed_mass"):
            ci[key + "_vs_" + ctrl] = data.base.ci(arr[key][:, 0], arr[ctrl][:, 0], ql.numpy())
    data.save(phase, split, results, ql, gl, idx, cls, cov, meta, sources(), {"phase": phase, "choices": choices,
              "paired_95ci": ci, "reference_top1_mean": float(ref["mass"][0]), "b1_replay_error": err,
              "seconds": time.monotonic() - start})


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
