"""Canonical verification of one pilot-selected trajectory intervention."""

import argparse
from collections import defaultdict
from pathlib import Path
import re

import numpy as np
import torch

from experiments.cls_trajectory_reflection import study
from experiments.layernorm_fiber import confirm

data = study.data
LOCK = data.OUT / "decision.json"
PRIMARY = "photo/9"


def sources():
    return {**study.sources(), **study.common.sources(Path(__file__))}


def lock():
    plan = data.evaluate.read(data.OUT / "plan.json")
    assert plan["primary"] == PRIMARY and plan["sources"] == study.sources()
    files = [data.OUT / f"full-{s}.json" for s in data.SPLITS]
    runs = list(map(data.evaluate.read, files))
    for s, path, rec in zip(data.SPLITS, files, runs, strict=True):
        assert rec["primary"] == PRIMARY and rec["sources"] == study.sources()
        assert (rec["queries"], rec["photos"]) == confirm.COUNTS[s]
        assert rec["scores"][PRIMARY][0] >= 75
        assert data.encode.sha(path.with_suffix(".npz")) == rec["npz_sha256"]
        assert rec["bank"] == runs[0]["bank"]
    mean = {k: np.mean([r["scores"][k] for r in runs], axis=0).tolist() for k in (PRIMARY, "carrier")}
    assert tuple(mean[PRIMARY]) > tuple(mean["carrier"])
    assert not LOCK.exists() and not (data.OUT / "canonical-tuberlin.json").exists()
    data.encode.write_json(LOCK, dict(primary=PRIMARY, sources=sources(), selection="mean mAP, then mean precision",
       means=mean, bank=runs[0]["bank"], seed=42, prior_tu_observed=True, inputs=[data.encode.sha(p) for p in files],
       plan=data.encode.sha(data.OUT / "plan.json"), checkpoint=study.common.capture.CHECKPOINT_SHA,
       comparison="carrier", b1=[601, 10, 601, 30]))
    print(data.encode.sha(LOCK), mean, flush=True)


@torch.inference_mode()
def run(split, sha, commit):
    data.setup()
    assert sha == data.encode.sha(LOCK) and re.fullmatch("[a-f0-9]{40}", commit)
    decision = data.evaluate.read(LOCK)
    assert decision["primary"] == PRIMARY and decision["sources"] == sources()
    if split == "tuberlin":
        for s in data.SPLITS:
            rec = data.evaluate.read(data.OUT / f"canonical-{s}.json")
            assert rec["decision"] == sha and rec["commit"] == commit and rec["max_error"] < 1e-6
    q, g, ql, gl, paths, cls, coverage, idx, meta, err, cov = study.common.prepare(split, "full")
    assert (len(ql), len(gl)) == confirm.COUNTS[split] and meta["bank_sha256"] == decision["bank"]
    fiber = study.Fiber(study.common.capture.reader())
    memory = study.single_noun.NounMatch(data.ROOT / "baselines/text601_k8_sum", study.common.capture.reference()[0])
    words = data.word_banks()
    through = data.evaluate.read(study.capture.CACHE / split / "ready.json")["through_chunk"]
    gh = study.history(paths["photo"], through)
    left, qe = study.read(q, "source", words["source"], memory, fiber, None, ["carrier"])
    right, ge = study.read(g, "target", words["target"], memory, fiber, gh, ["carrier", "9"])
    metric = (200, 200) if split == "sketchy_2" else (0, 100)
    hist = defaultdict(list)
    for i in range(0, len(ql), 64):
        sl = slice(i, i + 64)
        _, v, _, like = study.common.similarities(q, g, cov, sl)
        for name, depth in (("carrier", "carrier"), (PRIMARY, "9")):
            mass = left["carrier", "mass"][sl] @ right[depth, "mass"].T
            point = left["carrier", "point"][sl] @ right[depth, "point"].T
            score = mass * ((point + v) / 2 * like)
            batch = list(zip(score.cpu(), ql[sl], strict=True))
            hist[name].append(data.evaluate.evaluate_batch(batch, gl, *metric))
        if i % 4096 == 0:
            print(split, i, flush=True)
    a = {k: torch.cat(v).numpy() for k, v in hist.items()}
    maximum = None
    if split in data.SPLITS:
        file = data.OUT / f"full-{split}.json"
        assert data.encode.sha(file) == decision["inputs"][data.SPLITS.index(split)]
        with np.load(file.with_suffix(".npz"), allow_pickle=False) as old:
            maximum = max(float(np.abs(a[k] - old[k]).max()) for k in a)
        assert maximum < 1e-6, maximum
    ci = data.base.ci(a[PRIMARY][:, 0], a["carrier"][:, 0], ql.numpy())
    data.save("canonical", split, hist, ql, gl, idx, cls, coverage, meta, sources(),
              dict(primary=PRIMARY, decision=sha, commit=commit, query=qe, photo=ge, paired_ci=ci,
                   max_error=maximum, b1_replay=err, evaluator=metric))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=(*confirm.COUNTS, "lock"))
    p.add_argument("--sha")
    p.add_argument("--commit")
    args = p.parse_args()
    if args.action == "lock":
        lock()
    else:
        run(args.action, args.sha, args.commit)
