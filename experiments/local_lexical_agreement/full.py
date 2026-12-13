"""Verify the pilot-selected order of latent location pooling and B1 agreement."""

import argparse
from collections import defaultdict
from pathlib import Path
import re

import numpy as np
import torch

from experiments.local_lexical_agreement import study
from experiments.layernorm_fiber import common, confirm, routes
from tf_sbir.layernorm_fiber import Fiber
from tf_sbir.single_noun import NounMatch


data = common.data
PRIMARY = "agree_first_before"
LOCK = data.OUT / "local-lock.json"


def sources():
    return {**study.sources(), **common.sources(Path(__file__))}


def pilot():
    files = [data.OUT / f"local-{s}.json" for s in data.SPLITS]
    rows = [data.evaluate.read(p) for p in files]
    assert all(r["sources"] == study.sources() for r in rows)
    means = {k: np.mean([r["scores"][k] for r in rows], axis=0).tolist() for k in rows[0]["scores"]}
    assert max(means, key=lambda k: tuple(means[k])) == PRIMARY
    return dict(winner=PRIMARY, pilot=[data.encode.sha(p) for p in files], means=means)


def freeze():
    files = [data.OUT / f"local-full-{s}.json" for s in data.SPLITS]
    rows = [data.evaluate.read(p) for p in files]
    assert all(r["sources"] == sources() and r["pilot"] == pilot() for r in rows)
    means = {k: np.mean([r["scores"][k] for r in rows], axis=0).tolist() for k in (PRIMARY, "control")}
    assert all(r["scores"][PRIMARY][0] >= 75 for r in rows)
    assert tuple(means[PRIMARY]) > tuple(means["control"])
    data.encode.write_json(LOCK, dict(primary=PRIMARY, means=means, files=[data.encode.sha(f) for f in files],
        sources=sources(), pilot=pilot(), earlier_tu_observed=True))


@torch.inference_mode()
def run(split, lock, commit):
    data.setup()
    pick = pilot()
    transfer = split == "tuberlin"
    if transfer:
        assert lock == data.encode.sha(LOCK) and re.fullmatch("[0-9a-f]{40}", commit)
        assert data.evaluate.read(LOCK)["sources"] == sources()
    q, g, ql, gl, paths, cls, coverage, idx, meta, err, cov = common.prepare(split, "full")
    assert (len(ql), len(gl)) == confirm.COUNTS[split]
    reader = common.capture.reader()
    fiber = Fiber(reader)
    memory = NounMatch(data.ROOT / "baselines/text601_k8_sum", common.capture.reference()[0])
    a, _ = routes.tables(fiber, memory, q, memory.draw, "source", "exchange")
    b, _ = routes.tables(fiber, memory, g, memory.photo, "target", "exchange")
    probs, error = study.pool(q, paths["sketch"], reader, fiber, memory)
    probs["control"] = a["updated"]
    replay = float((probs["replay"] - probs["control"]).abs().max())
    assert replay < 1e-4
    # Compare the exact same word-specific Jensen penalty to a wrong-word control.
    support = probs[PRIMARY] / probs["replay"].clamp_min(1e-30)
    probs["wrong_before"] = torch.nn.functional.normalize(probs["replay"] * support.roll(301, 1), p=1)
    metric = (200, 200) if split == "sketchy_2" else (0, 100)
    hist = defaultdict(list)
    arms = ("control", PRIMARY) if transfer else ("control", PRIMARY, "agree_first", "move_inside", "wrong_before")
    for i in range(0, len(ql), 64):
        sl = slice(i, i + 64)
        _, vis, _, like = common.similarities(q, g, cov, sl)
        geom = ((a["t"][sl] @ b["h"].T + vis) / 2) * like
        for key in arms:
            score = (probs[key][sl] @ b["lex"].T) * geom
            if key in ("control", PRIMARY):
                value = data.evaluate.evaluate_batch(list(zip(score.cpu(), ql[sl], strict=True)), gl, *metric)
            else:
                value = data.metric(score, ql[sl], gl, split, canonical=i % 4096 == 0)
            hist[key].append(value)
        if i % 2048 == 0:
            print(split, i, replay, error, flush=True)
    scores = {k: torch.cat(v).numpy()[:, 0] for k, v in hist.items()}
    ci = {k: data.base.ci(scores[PRIMARY], v, ql.numpy()) for k, v in scores.items() if k != PRIMARY}
    data.save("local-full", split, hist, ql, gl, idx, cls, coverage, meta, sources(),
              dict(phase="full", b1_replay=err, error=error, replay=replay, pilot=pick, primary=PRIMARY,
                   paired_ci=ci, lock=lock, commit=commit, canonical=[PRIMARY, "control"]))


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
