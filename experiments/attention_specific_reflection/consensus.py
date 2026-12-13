"""Keep each head's patch mass, using a common conditional distribution over positions."""

import argparse
from collections import defaultdict
from pathlib import Path
import re

import numpy as np
import torch
from torch.nn import functional as F

from experiments.attention_specific_reflection import anchors, shrinkage, study
from experiments.layernorm_fiber import common, confirm
from tf_sbir.layernorm_fiber import Fiber
from tf_sbir.single_noun import NounMatch


data = common.data
LOCK = data.OUT / "consensus-lock.json"
PRIMARY = "consensus/oas"


def sources():
    return {**shrinkage.sources(), **common.sources(Path(__file__), Path(shrinkage.__file__))}


def selection():
    files = [data.OUT / f"shrinkage-{s}.json" for s in data.SPLITS]
    runs = [data.evaluate.read(p) for p in files]
    assert all(r["sources"] == shrinkage.sources() for r in runs)
    methods = [k for k in runs[0]["scores"] if not k.startswith(("shifted", "copy"))]
    means = {k: np.mean([v["scores"][k] for v in runs], axis=0).tolist() for k in methods}
    assert max(means, key=lambda k: tuple(means[k])) == PRIMARY
    return dict(inputs=[data.encode.sha(f) for f in files], primary=PRIMARY, means=means)


def freeze():
    files = [data.OUT / f"consensus-{s}.json" for s in data.SPLITS]
    runs = [data.evaluate.read(p) for p in files]
    assert all(r["sources"] == sources() and r["selection"] == selection() for r in runs)
    means = {k: np.mean([r["scores"][k] for r in runs], axis=0).tolist() for k in (PRIMARY, "control")}
    assert all(r["scores"][PRIMARY][0] >= 75 for r in runs)
    assert tuple(means[PRIMARY]) > tuple(means["control"])
    data.encode.write_json(LOCK, dict(primary=PRIMARY, sources=sources(), means=means,
                           inputs=[data.encode.sha(f) for f in files], selection=selection(),
                           bank=runs[0]["bank"], previous_tu_observed=True))
    print(data.encode.sha(LOCK), means, flush=True)


@torch.inference_mode()
def run(split, lock, commit):
    data.setup()
    transfer = split == "tuberlin"
    selected = selection()
    if transfer:
        assert data.encode.sha(LOCK) == lock and re.fullmatch("[0-9a-f]{40}", commit)
        rec = data.evaluate.read(LOCK)
        assert rec["selection"] == selected and rec["sources"] == sources()
    q, g, ql, gl, paths, cls, coverage, idx, meta, err, cov = common.prepare(split, "full")
    assert (len(ql), len(gl)) == confirm.COUNTS[split]
    fiber = Fiber(common.capture.reader())
    memory = NounMatch(data.ROOT / "baselines/text601_k8_sum", common.capture.reference()[0])
    for x, role in ((q, "sketch"), (g, "photo")):
        study.populate(x, paths[role], split)
    lhs, _ = study.original(fiber, memory, q, "source")
    rhs, _ = study.original(fiber, memory, g, "target")
    bank = torch.load(anchors.FILE, weights_only=True, mmap=True)
    assert bank["signature"] == anchors.signature() and bank["bank"] == meta["bank_sha256"]
    if transfer:
        assert rec["bank"] == bank["bank"]
    ref = {k: v.cuda() for k, v in bank["fields"].items()}
    embeddings = {"control": (q["v"], g["v"])}
    rho = {}
    for k, field in (("all", "m"), ("consensus", "consensus")):
        if transfer and k != "consensus":
            continue
        seen, a, b = (F.normalize(x[field] @ fiber.visual.proj) for x in (ref, q, g))
        for rule, mu, white, value in shrinkage.operators(seen):
            name = k + "/" + rule
            if name == "all/floor" or transfer and name != PRIMARY:
                continue
            embeddings[name] = (F.normalize((a - mu) @ white), F.normalize((b - mu) @ white))
            rho[k] = value
    metric = (200, 200) if split == "sketchy_2" else (0, 100)
    hist = defaultdict(list)
    for i in range(0, len(ql), 64):
        sl = slice(i, i + 64)
        _, _, _, like = common.similarities(q, g, cov, sl)
        text = lhs["t"][sl] @ rhs["h"].T
        word = lhs["updated"][sl] @ rhs["lex"].T
        for name, (left, right) in embeddings.items():
            vis = left[sl] @ right.T
            score = word * (((text + vis) / 2) * like)
            if name in ("control", PRIMARY):
                val = data.evaluate.evaluate_batch(list(zip(score.cpu(), ql[sl], strict=True)), gl, *metric)
            else:
                val = data.metric(score, ql[sl], gl, split, canonical=i % 4096 == 0)
            hist[name].append(val)
        if i % 4096 == 0:
            print(split, i, flush=True)
    a = {k: torch.cat(v).numpy()[:, 0] for k, v in hist.items()}
    ci = {k: data.base.ci(a[PRIMARY], v, ql.numpy()) for k, v in a.items() if k != PRIMARY}
    data.save("consensus", split, hist, ql, gl, idx, cls, coverage, meta, sources(),
              dict(phase="full", b1_replay=err, oas=rho, selection=selected, primary=PRIMARY,
                   lock=lock, commit=commit, paired_ci=ci, canonical=[PRIMARY, "control"]))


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
