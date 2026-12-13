"""Diagnose competing-word effects with a spatial independence intervention on Sketchy."""

import argparse
from collections import defaultdict
from pathlib import Path

import torch

from experiments.layernorm_fiber import common, routes
from experiments.local_lexical_agreement import full
from tf_sbir import patch_competition_attribution as method
from tf_sbir import patch_logit_evidence as evidence
from tf_sbir.data import CLIP_MEAN, CLIP_STD, threaded_batches
from tf_sbir.layernorm_fiber import Fiber
from tf_sbir.single_noun import NounMatch


data = common.data


def sources():
    return {**full.sources(), **common.sources(Path(__file__), Path(method.__file__))}


def spatial(paths, reader, words):
    mean = torch.tensor(CLIP_MEAN, device="cuda")[:, None, None]
    sd = torch.tensor(CLIP_STD, device="cuda")[:, None, None]
    steps = data.encode.Pixels(common.capture.CACHE / "pixels", paths)
    hist = defaultdict(list)
    check, independence, invariant = 0., 0., 0.
    for i, b in enumerate(threaded_batches(steps, 48, 2, True)):
        pixels = b.cuda(non_blocking=True).permute(0, 3, 1, 2).contiguous().float() / 255
        _, u, delta, raw, _ = evidence.decompose(reader, (pixels - mean) / sd)
        fields, err, mass, logits = method.compute(u, delta, raw, words)
        check = max(check, float(err))
        if i % 40 == 0:
            weights = mass[:2].double()
            logits = logits[:2].double()
            actual, intrinsic, global_factor, residual = method.factors(weights, logits)
            oracle = method.explicit(weights, logits)
            independence = max(independence, float((oracle - intrinsic - global_factor).abs().max()))
            changed = logits + logits[:, :, :1].roll(13, 1)
            shifted = method.factors(weights, changed)
            invariant = max(invariant, max(float((x - y).abs().max()) for x, y in zip(
                (actual, intrinsic, global_factor, residual), shifted, strict=True)))
        for k, v in fields.items():
            hist[k].append(v)
    assert check < 5e-5 and max(independence, invariant) < 1e-10, (check, independence, invariant)
    return {k: torch.cat(v) for k, v in hist.items()}, dict(affinity=check, product=independence, gauge=invariant)


@torch.inference_mode()
def run(split):
    data.setup()
    q, g, ql, gl, paths, cls, coverage, idx, meta, err, cov = common.prepare(split, "full")
    reader = common.capture.reader()
    fiber = Fiber(reader)
    memory = NounMatch(data.ROOT / "baselines/text601_k8_sum", common.capture.reference()[0])
    a, _ = routes.tables(fiber, memory, q, memory.draw, "source", "exchange")
    b, _ = routes.tables(fiber, memory, g, memory.photo, "target", "exchange")
    fields, checks = spatial(paths["sketch"], reader, memory.draw)
    logprior = a["updated"].clamp_min(1e-35).log()
    outcomes = {"control": a["updated"]}
    for name in ("intrinsic", "dependence", "observed"):
        outcomes[name] = (logprior + fields[name]).softmax(1)
    outcomes["misassigned"] = (logprior + fields["dependence"].roll(301, 1)).softmax(1)
    exposure = {}
    for name, p in outcomes.items():
        # These statistics describe outputs only. Never feed them into ranking.
        exposure[name] = p.argmax(1).cpu().numpy()
    print(split, "ready", checks, flush=True)
    hist = defaultdict(list)
    for i in range(0, len(ql), 64):
        sl = slice(i, i + 64)
        _, vis, _, like = common.similarities(q, g, cov, sl)
        geom = ((a["t"][sl] @ b["h"].T + vis) / 2) * like
        for k, p in outcomes.items():
            score = (p[sl] @ b["lex"].T) * geom
            hist[k].append(data.metric(score, ql[sl], gl, split, canonical=i % 2048 == 0))
        if i % 4096 == 0:
            print(split, i, flush=True)
    extra = {"winner_" + k: v for k, v in exposure.items()}
    ids = torch.stack([outcomes[k].argmax(1) for k in ("control", "observed")], dim=1)
    for k in ("intrinsic", "dependence", "observed"):
        extra["factor_" + k] = fields[k].gather(1, ids).cpu().numpy()
    extra["margin"] = logprior.gather(1, ids).cpu().numpy()
    data.save("competition", split, hist, ql, gl, idx, cls, coverage, meta, sources(),
              dict(phase="full", b1_replay=err, checks=checks, primary="dependence"), extra)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=data.SPLITS)
    run(p.parse_args().split)
