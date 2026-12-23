"""Does B1's domain-corrected noun order identify photo words missed by the spatial reading?"""

import argparse
from collections import defaultdict
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from experiments.lexical_rank_calibration import common as data, transport
from tf_sbir import lexical_rank_calibration as calibration


SETTINGS = tuple((k, beta) for k in (16, 601) for beta in (10, 30))
FAMILIES = ("log_pool", "mixture")


def sources():
    return data.sources(Path(__file__), Path(transport.__file__), Path(calibration.__file__))


def read(original, b1, k, beta):
    vals, ids = b1.clamp_min(1e-35).log().topk(k, dim=1)
    other = torch.zeros_like(b1).scatter_(1, ids, ((beta / 10) * vals).softmax(1))
    return other, F.normalize((original * other).sqrt(), p=1, dim=1), (original + other) / 2


def select():
    files = [data.OUT / f"b1-pilot-{s}.json" for s in data.SPLITS]
    rows = [data.evaluate.read(f) for f in files]
    assert all(r["sources"] == sources() for r in rows)
    avg = {n: np.mean([r["scores"][n] for r in rows], axis=0).tolist() for n in rows[0]["scores"]}
    choices = {m: max((n for n in avg if n.startswith(m + "/")), key=lambda n: tuple(avg[n])) for m in FAMILIES}
    primary = max(choices.values(), key=lambda n: tuple(avg[n]))
    data.encode.write_json(data.OUT / "b1-shortlist.json", {"sources": sources(), "choices": choices, "primary": primary,
                           "means": avg, "pilot_sha256": [data.encode.sha(f) for f in files]})
    print(choices, primary, flush=True)


@torch.inference_mode()
def run(split, phase):
    data.setup()
    start = time.monotonic()
    q, g, qp, ql, gl, paths, classes, cov, idx, meta, err, _ = data.prepare(split, phase)
    b1 = q["b1_p"]
    post = {"value": qp, "soft/query": F.normalize(qp.sqrt(), p=1, dim=1)}
    primary = None
    if phase == "full":
        lock = data.evaluate.read(data.OUT / "b1-shortlist.json")
        assert lock["sources"] == sources()
        settings = sorted({tuple(map(int, n.split("/")[1:])) for n in lock["choices"].values()})
        primary = lock["primary"]
    else:
        settings = SETTINGS
    for k, beta in settings:
        cand, logpool, mixture = read(qp, b1, k, beta)
        post[f"b1/{k}/{beta}"] = cand
        for family, p in zip(FAMILIES, (logpool, mixture), strict=True):
            key = f"{family}/{k}/{beta}"
            post[key] = p
            if key != primary:
                continue
            post[key + "/identity"] = transport.confidence(qp, p, "identity")
            post[key + "/confidence"] = transport.confidence(qp, p, "confidence")
            post[key + "/entropy"] = calibration.equal_entropy(qp, p)
            incorrect = cand.roll(301, 1)
            post[key + "/wrong"] = F.normalize((qp * incorrect).sqrt(), p=1, dim=1) if family == "log_pool" else (qp + incorrect) / 2
    results = defaultdict(list)
    for i in range(0, len(ql), 64):
        sl = slice(i, i + 64)
        b = q["b1_dual"][sl] @ g["h"].T
        v = q["v"][sl] @ g["v"].T
        geom = (b + v) / 2
        def record(name, x):
            results[name].append(data.metric(x, ql[sl], gl, split, canonical=i % 4096 == 0))
        for tag, p in post.items():
            w = p[sl] @ g["p"].T
            record(tag, w * geom)
            if tag == primary:
                for n, score in (("words", w), ("b1_geometry", w * b), ("visual_geometry", w * v)):
                    record(tag + "/" + n, score)
        if i % 4096 == 0:
            print(split, phase, i, flush=True)
    diag, ci = {}, {}
    if primary:
        source = data.source_photos(paths, g["p"])[0][idx].argmax(1)
        for key in ("value", "b1/" + primary.split("/", 1)[1], primary):
            p = post[key]
            rank = 1 + (p > p.gather(1, source[:, None])).sum(1)
            diag[key] = {str(n): float(((rank <= n) & (p.gather(1, source[:, None])[:, 0] > 0)).float().mean())
                         for n in (1, 4, 8, 16, 32)}
        arr = {n: torch.cat(v).numpy()[:, 0] for n, v in results.items()}
        for k in ("value", "soft/query", *(primary + "/" + s for s in ("identity", "confidence", "entropy", "wrong"))):
            ci[k] = data.base.ci(arr[primary], arr[k], ql.numpy())
    data.save("b1-" + phase, split, results, ql, gl, idx, classes, cov, meta, sources(),
              {"phase": phase, "primary": primary, "choices": settings, "source_top_recovery": diag,
               "paired_95ci": ci, "b1_replay_error": err, "seconds": time.monotonic() - start})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=data.SPLITS)
    parser.add_argument("--phase", choices=("pilot", "full"), default="pilot")
    parser.add_argument("--shortlist", action="store_true")
    args = parser.parse_args()
    if args.shortlist:
        select()
    else:
        run(args.split, args.phase)
