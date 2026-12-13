"""Check if the erasure mechanism needs name identities or only concentration."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from experiments.lexical_miss_channel import study
from experiments.layernorm_fiber import common, routes
from tf_sbir import lexical_miss_channel
from tf_sbir import patch_logit_evidence
from tf_sbir.data import CLIP_MEAN, CLIP_STD, threaded_batches
from tf_sbir.layernorm_fiber import Fiber
from tf_sbir.single_noun import NounMatch


data = common.data


def controls(x, u, delta, raw, words, prior):
    length = delta.norm(dim=2)
    radius = length.sum(dim=1, keepdim=True).clamp_min(1e-20)
    mass = length / radius
    dirs = torch.nn.functional.normalize(raw, dim=2)
    centered = dirs - (mass[:, :, None] * dirs).sum(1, keepdim=True)
    patch = (100 * ((u[:, None] + radius[:, :, None] * centered) @ words.T)).softmax(2)
    logits = prior.clamp_min(1e-35).log() + 100 * ((x - u) @ words.T)
    b = logits.softmax(1)
    observed, error = lexical_miss_channel.evidence(mass, patch, b)
    # Mean over ALL permutations is exact by linearity. Perfect assignment
    # and reversed assignment are its two extrema by rearrangement.
    v = (mass[:, :, None] * patch.sqrt()).sum(1)
    r = b.sqrt()
    high, low = v.sort(1).values, r.sort(1).values
    agree = (v * r).sum(1, keepdim=True)
    expected = v.sum(1, keepdim=True) * r.mean(1, keepdim=True)
    upper = (high * low).sum(1, keepdim=True)
    lower = (high * low.flip(1)).sum(1, keepdim=True)
    checks = max(float(error), float((agree - observed["support"]).abs().max()),
                 float((agree - upper).max()), float((lower - agree).max()))
    assert checks < 1e-5
    return dict(p=observed["accepted"], actual=agree, average=expected, best=upper, worst=lower), checks


@torch.inference_mode()
def run(split):
    data.setup()
    q, g, ql, gl, paths, cls, coverage, idx, meta, err, cov = common.prepare(split, "full")
    reader = common.capture.reader()
    fiber = Fiber(reader)
    memory = NounMatch(data.ROOT / "baselines/text601_k8_sum", common.capture.reference()[0])
    a, _ = routes.tables(fiber, memory, q, memory.draw, "source", "exchange")
    b, _ = routes.tables(fiber, memory, g, memory.photo, "target", "exchange")
    mean = torch.tensor(CLIP_MEAN, device="cuda")[:, None, None]
    sd = torch.tensor(CLIP_STD, device="cuda")[:, None, None]
    dataset = data.encode.Pixels(common.capture.CACHE / "pixels", paths["sketch"])
    panel = defaultdict(list)
    maximum, pos = 0., 0
    for i, batch in enumerate(threaded_batches(dataset, 48, 2, True)):
        pixels = batch.cuda(non_blocking=True).permute(0, 3, 1, 2).contiguous().float() / 255
        _, u, delta, raw, _ = patch_logit_evidence.decompose(reader, (pixels - mean) / sd)
        sl = slice(pos, pos + len(u))
        v, _ = routes.candidate(fiber, q["c"][sl], q["m"][sl], "exchange")
        out, check = controls(v, u, delta, raw, memory.draw, memory.prior(v, 601, 10).float())
        maximum = max(maximum, check)
        for k, value in out.items():
            panel[k].append(value)
        pos += len(u)
        if i % 100 == 0:
            print(split, pos, maximum, flush=True)
    assert pos == len(ql)
    weights = {k: torch.cat(v) for k, v in panel.items()}
    p = weights.pop("p")
    hist = defaultdict(list)
    for i in range(0, len(ql), 64):
        sl = slice(i, i + 64)
        _, v, _, like = common.similarities(q, g, cov, sl)
        geometry = ((a["t"][sl] @ b["h"].T + v) / 2) * like
        for key, value in weights.items():
            if key == "actual":
                continue
            z = value[sl] * p[sl] + (1 - value[sl]) / p.shape[1]
            score = (z @ b["lex"].T) * geometry
            hist[key].append(data.metric(score, ql[sl], gl, split, canonical=i % 4096 == 0))
        if i % 4096 == 0:
            print(split, "rank", i, flush=True)
    extra = {"support_" + k: v.flatten().cpu().numpy() for k, v in weights.items()}
    data.save("assignment", split, hist, ql, gl, idx, cls, coverage, meta,
              {**study.sources(), **common.sources(Path(__file__))},
              dict(phase="full", b1_replay=err, error=maximum), extra)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=data.SPLITS)
    run(p.parse_args().split)
