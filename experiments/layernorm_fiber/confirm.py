"""Freeze the sole pilot nomination after full Sketchy, then replay canonical KD-SBIR."""

import argparse
from collections import defaultdict
from pathlib import Path
import re

import numpy as np
import torch
from torch.nn import functional as F

from experiments.layernorm_fiber import common, study
from tf_sbir import layernorm_fiber as model

data = common.data
PRIMARY = "both/carrier/toward"
COUNTS = {"sketchy_1": (14179, 17100), "sketchy_2": (12694, 12552), "tuberlin": (2130, 27262)}
LOCK = data.OUT / "decision.json"


def sources():
    return {**study.sources(), **common.sources(Path(__file__))}


def freeze():
    assert not LOCK.exists()
    plan = data.evaluate.read(data.OUT / "plan.json")
    assert plan["primary"] == PRIMARY and plan["sources"] == study.sources()
    files = [data.OUT / f"fiber-full-{s}.json" for s in data.SPLITS]
    runs = [data.evaluate.read(f) for f in files]
    assert len({r["bank"] for r in runs}) == 1
    for r, name, path in zip(runs, data.SPLITS, files, strict=True):
        assert (r["queries"], r["photos"]) == COUNTS[name]
        assert r["primary"] == PRIMARY and r["sources"] == study.sources()
        assert data.encode.sha(path.with_suffix(".npz")) == r["npz_sha256"]
        assert r["scores"][PRIMARY][0] >= 75
        with np.load(path.with_suffix(".npz"), allow_pickle=False) as a:
            np.testing.assert_array_equal(a["query_index"], np.arange(r["queries"]))
            for k, metrics in r["scores"].items():
                np.testing.assert_allclose(100 * a[k].mean(0, dtype=np.float64), metrics, atol=1e-7, rtol=0)
    mean = {n: np.mean([r["scores"][n] for r in runs], axis=0).tolist()
            for n in (PRIMARY, "base", "both/raw")}
    assert tuple(mean[PRIMARY]) > tuple(mean["both/raw"])
    data.encode.write_json(LOCK, {
        "primary": PRIMARY, "seed": 42, "sources": sources(), "bank": runs[0]["bank"],
        "checkpoint": common.capture.CHECKPOINT_SHA, "sketchy_mean": mean,
        "sketchy_scores": [r["scores"][PRIMARY] for r in runs],
        "k": 601, "beta_lex": 10, "beta_dual": 30, "posterior": "value_control_mix",
        "visual": "whitened patch and dual B1 with fixed joint 16+16 covariance",
        "inputs": [data.encode.sha(p) for p in files], "plan": data.encode.sha(data.OUT / "plan.json"),
        "counts": COUNTS, "comparison": ["base", PRIMARY], "prior_tu_observed": True,
        "note": "Follow-up transfer of a preselected Sketchy arm. Earlier TU baseline and raw-null results were observed."})
    print(data.encode.sha(LOCK), mean, flush=True)


def corrected(x, words, fiber, exponent):
    parts = []
    for i in range(0, len(x["u"]), 128):
        sl = slice(i, i + 128)
        u = fiber.transform(x["c"][sl], x["m"][sl], "carrier")
        diff = 100 * ((u - x["u"][sl]) @ words.T)
        parts.append((x["lex"][sl].clamp_min(1e-35).log() + exponent * diff).softmax(1))
    return torch.cat(parts)


@torch.inference_mode()
def run(split, sha, git_commit):
    data.setup()
    assert data.encode.sha(LOCK) == sha and re.fullmatch("[a-f0-9]{40}", git_commit)
    lock = data.evaluate.read(LOCK)
    assert lock["primary"] == PRIMARY and lock["sources"] == sources()
    assert lock["checkpoint"] == common.capture.CHECKPOINT_SHA
    if split == "tuberlin":
        for s in data.SPLITS:
            replay = data.evaluate.read(data.OUT / f"canonical-{s}.json")
            assert replay["decision"] == sha and replay["commit"] == git_commit
            assert max(replay["per_query_error"].values()) < 1e-6
    q, g, ql, gl, paths, cls, coverage, idx, meta, err, cov = common.prepare(split, "full")
    assert lock["bank"] == meta["bank_sha256"] and (len(ql), len(gl)) == COUNTS[split]
    assert list(COUNTS[split]) == lock["counts"][split]
    np.testing.assert_array_equal(idx, np.arange(len(ql)))
    words = data.word_banks()
    fiber = model.Fiber(common.capture.reader())
    pq = corrected(q, words["source"], fiber, .5)
    pg = corrected(g, words["target"], fiber, 1.)
    metric = (200, 200) if split == "sketchy_2" else (0, 100)
    hist = defaultdict(list)
    for i in range(0, len(ql), 64):
        sl = slice(i, i + 64)
        b, v, plain, like = common.similarities(q, g, cov, sl)
        geometry = ((b + v) / 2) * like
        for tag, scores in (("base", plain * geometry), (PRIMARY, (pq[sl] @ pg.T) * geometry)):
            batch = list(zip(scores.cpu(), ql[sl], strict=True))
            hist[tag].append(data.evaluate.evaluate_batch(batch, gl, *metric))
        if i % 4096 == 0:
            print(split, i, flush=True)
    arrays = {k: torch.cat(v).numpy() for k, v in hist.items()}
    errors = {}
    if split in data.SPLITS:
        f = data.OUT / f"fiber-full-{split}.json"
        assert data.encode.sha(f) == lock["inputs"][data.SPLITS.index(split)]
        with np.load(f.with_suffix(".npz"), allow_pickle=False) as old:
            errors = {k: float(np.abs(v - old[k]).max()) for k, v in arrays.items()}
        assert max(errors.values()) < 1e-6, errors
    ci = data.base.ci(arrays[PRIMARY][:, 0], arrays["base"][:, 0], ql.numpy())
    data.save("canonical", split, hist, ql, gl, idx, cls, coverage, meta, sources(), {
        "primary": PRIMARY, "decision": sha, "commit": git_commit, "evaluator": metric,
        "per_query_error": errors, "paired_95ci": ci, "b1_replay": err})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("freeze", *COUNTS))
    p.add_argument("--sha")
    p.add_argument("--commit")
    args = p.parse_args()
    if args.action == "freeze":
        freeze()
    else:
        run(args.action, args.sha, args.commit)
