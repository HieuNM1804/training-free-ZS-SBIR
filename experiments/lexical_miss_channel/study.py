"""Test a missing lexical witness at fixed geometry against confidence and allocation controls."""

import argparse
from collections import defaultdict
from pathlib import Path
import re

import numpy as np
import torch

from experiments.layernorm_fiber import common, confirm, routes
from experiments.local_lexical_agreement import full
from tf_sbir import lexical_miss_channel as method
from tf_sbir import patch_logit_evidence as evidence
from tf_sbir.data import CLIP_MEAN, CLIP_STD, threaded_batches
from tf_sbir.layernorm_fiber import Fiber
from tf_sbir.single_noun import NounMatch


data = common.data
PRIMARY = "retained"
LOCK = data.OUT / "miss-lock.json"


def sources():
    return {**full.sources(), **common.sources(Path(__file__), Path(method.__file__))}


def freeze():
    files = [data.OUT / f"miss-{s}.json" for s in data.SPLITS]
    records = [data.evaluate.read(f) for f in files]
    assert all(r["primary"] == PRIMARY and r["sources"] == sources() for r in records)
    assert all(r["scores"][PRIMARY][0] >= 75 for r in records)
    assert all(r["misses"][PRIMARY] < r["misses"]["accepted"] for r in records)
    means = {k: np.mean([r["scores"][k] for r in records], axis=0).tolist()
             for k in (PRIMARY, "accepted", "half", "global")}
    assert tuple(means[PRIMARY]) > max(tuple(means[k]) for k in means if k != PRIMARY)
    data.encode.write_json(LOCK, dict(primary=PRIMARY, means=means, inputs=[data.encode.sha(f) for f in files],
                           sources=sources(), earlier_tu_observed=True))


def read(reader, fiber, memory, q, names):
    mean = torch.tensor(CLIP_MEAN, device="cuda")[:, None, None]
    sd = torch.tensor(CLIP_STD, device="cuda")[:, None, None]
    images = data.encode.Pixels(common.capture.CACHE / "pixels", names)
    outs = defaultdict(list)
    pos, worst = 0, 0.
    for i, b in enumerate(threaded_batches(images, 48, 2, True)):
        pixels = b.cuda(non_blocking=True).permute(0, 3, 1, 2).contiguous().float() / 255
        _, u, delta, raw, _ = evidence.decompose(reader, (pixels - mean) / sd)
        sl = slice(pos, pos + len(u))
        v, _ = routes.candidate(fiber, q["c"][sl], q["m"][sl], "exchange")
        prior = memory.prior(v, 601, 10).float()
        values, discrepancy = method.read(v, u, delta, raw, memory.draw, prior)
        worst = max(worst, float(discrepancy), float((q["u"][sl] - u).abs().max()))
        assert worst < 1e-5, worst
        for key, x in values.items():
            outs[key].append(x)
        pos += len(u)
        if i % 100 == 0:
            print("encoded", pos, worst, flush=True)
    assert pos == len(q["u"])
    return {k: torch.cat(v) for k, v in outs.items()}, worst


@torch.inference_mode()
def run(split, lock, commit):
    data.setup()
    transfer = split == "tuberlin"
    if transfer:
        assert data.encode.sha(LOCK) == lock and re.fullmatch("[0-9a-f]{40}", commit)
        assert data.evaluate.read(LOCK)["sources"] == sources()
    q, g, ql, gl, paths, cls, coverage, idx, meta, err, cov = common.prepare(split, "full")
    assert (len(ql), len(gl)) == confirm.COUNTS[split]
    reader = common.capture.reader()
    fiber = Fiber(reader)
    memory = NounMatch(data.ROOT / "baselines/text601_k8_sum", common.capture.reference()[0])
    a, _ = routes.tables(fiber, memory, q, memory.draw, "source", "exchange")
    b, _ = routes.tables(fiber, memory, g, memory.photo, "target", "exchange")
    out, worst = read(reader, fiber, memory, q, paths["sketch"])
    p = out["accepted"]
    prior = 1 / p.shape[1]
    def erase(amount):
        return amount * p + (1 - amount) * prior
    arms = {"accepted": p, PRIMARY: out[PRIMARY]}
    if not transfer:
        arms.update(half=erase(.5), arithmetic=out["arithmetic"], complementary=erase(1 - out["support"]))
        arms["global"] = erase(out["global_support"])
    metric = (200, 200) if split == "sketchy_2" else (0, 100)
    hist = defaultdict(list)
    for i in range(0, len(ql), 64):
        sl = slice(i, i + 64)
        _, v, _, like = common.similarities(q, g, cov, sl)
        geometry = ((a["t"][sl] @ b["h"].T + v) / 2) * like
        for key, z in arms.items():
            scores = (z[sl] @ b["lex"].T) * geometry
            if key in (PRIMARY, "accepted"):
                results = data.evaluate.evaluate_batch(list(zip(scores.cpu(), ql[sl], strict=True)), gl, *metric)
            else:
                results = data.metric(scores, ql[sl], gl, split, canonical=i % 4096 == 0)
            hist[key].append(results)
        if i % 4096 == 0:
            print("scored", split, i, flush=True)
    a = {k: torch.cat(v).numpy() for k, v in hist.items()}
    misses = {k: int((v[:, 1] == 0).sum()) for k, v in a.items()}
    extra = dict(support=out["support"].flatten().cpu().numpy(), pooled_support=out["global_support"].flatten().cpu().numpy(),
                 concentration=p.square().sum(1).cpu().numpy(), entropy=-(p * p.clamp_min(1e-35).log()).sum(1).cpu().numpy())
    data.save("miss", split, hist, ql, gl, idx, cls, coverage, meta, sources(),
              dict(phase="full", b1_replay=err, primary=PRIMARY, misses=misses, error=worst,
                   lock=lock, commit=commit, evaluator=metric), extra)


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
