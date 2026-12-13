"""Repeat the prior B1 calibration panel after changing the order of lexical agreement."""

import argparse
from collections import defaultdict
from itertools import product
from pathlib import Path
import re

import numpy as np
import torch
from torch.nn import functional as F

from experiments.layernorm_fiber import common, confirm, retune, routes
from experiments.local_lexical_agreement import full, study
from tf_sbir.layernorm_fiber import Fiber
from tf_sbir.single_noun import NounMatch


data = common.data
PLAN = data.OUT / "calibration-plan.json"
LOCK = data.OUT / "calibration-lock.json"
LEX = retune.LEXICAL + [(601, 0)]
TEXT = retune.TEXT
REFERENCE = retune.REFERENCE


def sources():
    return {**full.sources(), **common.sources(Path(__file__), Path(retune.__file__))}


def decision(phase):
    dst = PLAN if phase == "pilot" else LOCK
    fs = [data.OUT / f"calibration-{phase}-{s}.json" for s in data.SPLITS]
    rows = [data.evaluate.read(f) for f in fs]
    assert all(r["sources"] == sources() for r in rows)
    mean = {k: np.mean([r["scores"][k] for r in rows], axis=0).tolist() for k in rows[0]["scores"]}
    if phase == "pilot":
        key = max(mean, key=lambda k: tuple(mean[k]))
    else:
        key = data.evaluate.read(PLAN)["key"]
        assert all(r["scores"][key][0] >= 75 for r in rows)
        assert tuple(mean[key]) > tuple(mean[REFERENCE]) and key != REFERENCE
    data.encode.write_json(dst, dict(key=key, phase=phase, means=mean, sources=sources(),
                           files=[data.encode.sha(f) for f in fs], earlier_tu_observed=True))
    print(key, mean[key], mean[REFERENCE], data.encode.sha(dst), flush=True)


@torch.inference_mode()
def run(split, phase, digest, commit):
    data.setup()
    transfer = split == "tuberlin"
    if transfer:
        assert phase == "full" and digest == data.encode.sha(LOCK) and re.fullmatch("[0-9a-f]{40}", commit)
        assert data.evaluate.read(LOCK)["sources"] == sources()
    choices = list(product(LEX, TEXT))
    selected = None
    if phase == "full":
        rec = data.evaluate.read(PLAN)
        assert rec["sources"] == sources()
        selected = rec["key"]
        a, b, c, d = map(int, selected.split("/"))
        choices = list(dict.fromkeys(product([(601, 10), (a, b)], [(601, 30), (c, d)])))
        if transfer:
            assert selected == data.evaluate.read(LOCK)["key"]
            choices = [pair for pair in choices if retune.tag(*pair) in (REFERENCE, selected)]
    q, g, ql, gl, paths, cls, coverage, idx, meta, err, cov = common.prepare(split, phase)
    reader = common.capture.reader()
    fiber = Fiber(reader)
    memory = NounMatch(data.ROOT / "baselines/text601_k8_sum", common.capture.reference()[0])
    rhs, _ = routes.tables(fiber, memory, g, memory.photo, "target", "exchange")
    probs, error = study.pool(q, [paths["sketch"][i] for i in idx], reader, fiber, memory)
    query = probs[full.PRIMARY]
    u = torch.cat([routes.candidate(fiber, c, m, "exchange")[0]
                   for c, m in zip(q["c"].split(128), q["m"].split(128), strict=True)])
    def prior(params):
        return torch.cat([memory.prior(batch, *params).float() for batch in u.split(128)])
    ref = prior((601, 10))
    lexical = {key: F.normalize(query * (prior(key) / ref.clamp_min(1e-35)).sqrt(), p=1)
               for key in dict.fromkeys(pair[0] for pair in choices)}
    lexical[601, 10] = query
    text = {key: torch.cat([F.normalize(t @ memory.dual_atoms) for t in prior(key).split(128)])
            for key in dict.fromkeys(pair[1] for pair in choices)}
    metric = (200, 200) if split == "sketchy_2" else (0, 100)
    hist = defaultdict(list)
    for i in range(0, len(ql), 64):
        sl = slice(i, i + 64)
        _, vis, _, like = common.similarities(q, g, cov, sl)
        words = {key: p[sl] @ rhs["lex"].T for key, p in lexical.items()}
        geoms = {key: (((t[sl] @ rhs["h"].T + vis) / 2) * like) for key, t in text.items()}
        for l, t in choices:
            score = words[l] * geoms[t]
            name = retune.tag(l, t)
            if phase == "full" and name in (selected, REFERENCE):
                values = data.evaluate.evaluate_batch(list(zip(score.cpu(), ql[sl], strict=True)), gl, *metric)
            else:
                values = data.metric(score, ql[sl], gl, split, canonical=i % 4096 == 0)
            hist[name].append(values)
        if i % 2048 == 0:
            print(split, phase, i, flush=True)
    if phase == "full":
        old = data.OUT / f"local-full-{split}.npz"
        assert data.encode.sha(old) == data.evaluate.read(old.with_suffix(".json"))["npz_sha256"]
        with np.load(old) as stored:
            np.testing.assert_allclose(torch.cat(hist[REFERENCE]).numpy(), stored[full.PRIMARY], rtol=0, atol=1e-6)
    data.save("calibration-" + phase, split, hist, ql, gl, idx, cls, coverage, meta, sources(),
              dict(phase=phase, b1_replay=err, error=error, selected=selected, reference=REFERENCE,
                   lock=digest, commit=commit))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=(*confirm.COUNTS, "select"))
    p.add_argument("--phase", choices=("pilot", "full"), default="pilot")
    p.add_argument("--lock")
    p.add_argument("--commit")
    args = p.parse_args()
    if args.action == "select":
        decision(args.phase)
    else:
        run(args.action, args.phase, args.lock, args.commit)
