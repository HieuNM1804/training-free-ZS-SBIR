"""Test matched directions on all Sketchy rows. Promote only the pilot winner to transfer."""

import argparse
from collections import defaultdict
from pathlib import Path
import re

import numpy as np
import torch

from experiments.attention_specific_reflection import study
from experiments.layernorm_fiber import common, confirm
from tf_sbir import attention_specific_reflection as method
from tf_sbir.layernorm_fiber import Fiber
from tf_sbir.single_noun import NounMatch


data = common.data
LOCK = data.OUT / "contrast-decision.json"
PRIMARY = "photo/uniform/equal"


def sources():
    return {**study.sources(), **common.sources(Path(__file__))}


def pilot():
    files = [data.OUT / f"contrast-pilot-{s}.json" for s in data.SPLITS]
    results = [data.evaluate.read(f) for f in files]
    assert all(r["sources"] == study.sources() for r in results)
    names = [k for k in results[0]["scores"] if not k.endswith("/B2") and "misaligned" not in k]
    scores = {k: np.mean([r["scores"][k] for r in results], axis=0).tolist() for k in names}
    winner = max(scores, key=lambda k: tuple(scores[k]))
    assert PRIMARY == winner, (winner, scores)
    return dict(winner=winner, inputs=[data.encode.sha(f) for f in files], mean=scores)


def freeze():
    files = [data.OUT / f"contrast-full-{s}.json" for s in data.SPLITS]
    results = [data.evaluate.read(f) for f in files]
    assert all(r["sources"] == sources() and r["pilot"] == pilot() for r in results)
    assert all(r["scores"][PRIMARY][0] >= 75 for r in results)
    means = {k: np.mean([r["scores"][k] for r in results], axis=0).tolist() for k in (PRIMARY, "control")}
    assert tuple(means[PRIMARY]) > tuple(means["control"])
    data.encode.write_json(LOCK, dict(primary=PRIMARY, means=means, files=[data.encode.sha(f) for f in files],
                           sources=sources(), pilot=pilot(), prior_transfer_observed=True))
    print(data.encode.sha(LOCK), means, flush=True)


@torch.inference_mode()
def run(split, lock, commit):
    data.setup()
    transfer = split == "tuberlin"
    selection = pilot()
    if transfer:
        assert data.encode.sha(LOCK) == lock and re.fullmatch("[0-9a-f]{40}", commit)
        record = data.evaluate.read(LOCK)
        assert record["sources"] == sources() and record["pilot"] == selection
    q, g, ql, gl, paths, cls, coverage, idx, meta, err, cov = common.prepare(split, "full")
    assert (len(ql), len(gl)) == confirm.COUNTS[split]
    fiber = Fiber(common.capture.reader())
    memory = NounMatch(data.ROOT / "baselines/text601_k8_sum", common.capture.reference()[0])
    study.populate(g, paths["photo"], split)
    if not transfer:
        study.populate(q, paths["sketch"], split)
    lhs, qc = study.original(fiber, memory, q, "source")
    rhs, gc = study.original(fiber, memory, g, "target")
    hist, checks = defaultdict(list), {"left": qc, "right": gc}
    candidates = {"control": (lhs, rhs)}
    for side, x in (("photo", g), ("sketch", q)):
        if transfer and side == "sketch":
            continue
        for k in (("uniform",) if transfer else ("uniform", "selective", "specific", "misaligned")):
            key = side + "/" + k + "/equal"
            v, checks[key] = study.images(fiber, memory, x, method.components(x)[k], True, side)
            candidates[key] = (lhs, v) if side == "photo" else (v, rhs)
    metric = (200, 200) if split == "sketchy_2" else (0, 100)
    for i in range(0, len(ql), 64):
        sl = slice(i, i + 64)
        _, v, _, like = common.similarities(q, g, cov, sl)
        for key, (a, b) in candidates.items():
            word = a["updated"][sl] @ b["lex"].T
            score = word * (((a["t"][sl] @ b["h"].T + v) / 2) * like)
            if key in (PRIMARY, "control"):
                val = data.evaluate.evaluate_batch(list(zip(score.cpu(), ql[sl], strict=True)), gl, *metric)
            else:
                val = data.metric(score, ql[sl], gl, split, canonical=i % 4096 == 0)
            hist[key].append(val)
            if not transfer and key != "control":
                b2 = q["u"][sl] @ b["u"].T if key.startswith("photo") else a["u"][sl] @ g["u"].T
                hist[key + "/B2"].append(data.metric(b2, ql[sl], gl, split, canonical=i % 4096 == 0))
        if i % 2048 == 0:
            print(split, i, flush=True)
    a = {k: torch.cat(v).numpy()[:, 0] for k, v in hist.items()}
    paired = [(PRIMARY, "control")]
    if not transfer:
        for side in ("sketch", "photo"):
            for tail in ("", "/B2"):
                paired.extend([(side + "/selective/equal" + tail, side + "/uniform/equal" + tail),
                               (side + "/specific/equal" + tail, side + "/uniform/equal" + tail)])
    statistics = {x + " minus " + y: [float(100 * (a[x].astype(float) - a[y]).mean()),
                  data.base.ci(a[x], a[y], ql.numpy())] for x, y in paired}
    data.save("contrast-full", split, hist, ql, gl, idx, cls, coverage, meta, sources(),
              dict(phase="full", b1_replay=err, checks=checks, pilot=selection, primary=PRIMARY,
                   lock=lock, commit=commit, paired=statistics, canonical=[PRIMARY, "control"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=(*confirm.COUNTS, "freeze"))
    p.add_argument("--lock")
    p.add_argument("--commit")
    args = p.parse_args()
    if args.split == "freeze":
        freeze()
    else:
        run(args.split, args.lock, args.commit)
