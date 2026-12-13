"""Test if agreement beyond the permutation null, rather than entropy, predicts a missing noun."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from experiments.lexical_miss_channel import negative_control, study
from experiments.layernorm_fiber import common, routes
from tf_sbir.layernorm_fiber import Fiber
from tf_sbir.single_noun import NounMatch
from tf_sbir.data import CLIP_MEAN, CLIP_STD, threaded_batches


data = common.data


def chance_corrected(actual, chance, maximum):
    # Under a mixture of matched and exchangeable identities, the expected
    # score is a convex combination of the two endpoint affinities.
    gain = actual - chance
    gap = maximum - chance
    return torch.where(gap > 1e-6, (gain / gap.clamp_min(1e-6)).clamp(0, 1), torch.zeros_like(actual))


def assignments(reader, fiber, memory, q, names):
    mean = torch.tensor(CLIP_MEAN, device="cuda")[:, None, None]
    sd = torch.tensor(CLIP_STD, device="cuda")[:, None, None]
    images = data.encode.Pixels(common.capture.CACHE / "pixels", names)
    hist = defaultdict(list)
    pos, worst = 0, 0.
    for b in threaded_batches(images, 48, 2, True):
        pixels = b.cuda(non_blocking=True).permute(0, 3, 1, 2).contiguous().float() / 255
        _, u, delta, raw, _ = negative_control.patch_logit_evidence.decompose(reader, (pixels - mean) / sd)
        sl = slice(pos, pos + len(u))
        v, _ = routes.candidate(fiber, q["c"][sl], q["m"][sl], "exchange")
        values, check = negative_control.controls(v, u, delta, raw, memory.draw, memory.prior(v, 601, 10).float())
        worst = max(worst, check)
        for k, value in values.items():
            hist[k].append(value)
        pos += len(u)
    assert pos == len(names)
    return {k: torch.cat(v) for k, v in hist.items()}, worst


@torch.inference_mode()
def run(split):
    data.setup()
    q, g, ql, gl, paths, cls, coverage, idx, meta, err, cov = common.prepare(split, "full")
    reader = common.capture.reader()
    fiber = Fiber(reader)
    memory = NounMatch(data.ROOT / "baselines/text601_k8_sum", common.capture.reference()[0])
    a, _ = routes.tables(fiber, memory, q, memory.draw, "source", "exchange")
    b, _ = routes.tables(fiber, memory, g, memory.photo, "target", "exchange")
    old = data.OUT / f"assignment-{split}.npz"
    out, error = assignments(reader, fiber, memory, q, paths["sketch"])
    actual, chance, maximum = out["actual"], out["average"], out["best"]
    p = out["p"]
    inverse = 1 / p.shape[1]
    scale = chance_corrected(actual, chance, maximum)
    # Negative control: certainty of one proposal, requiring no match between two readings.
    concentration = (p.square().sum(1, keepdim=True) - inverse) / (1 - inverse)
    arms = {"calibrated": scale, "concentration": concentration, "inverted": 1 - scale}
    hist = defaultdict(list)
    for i in range(0, len(ql), 64):
        sl = slice(i, i + 64)
        _, vis, _, like = common.similarities(q, g, cov, sl)
        geom = ((a["t"][sl] @ b["h"].T + vis) / 2) * like
        for key, weight in arms.items():
            z = weight[sl] * p[sl] + (1 - weight[sl]) * inverse
            score = (z @ b["lex"].T) * geom
            hist[key].append(data.metric(score, ql[sl], gl, split, canonical=i % 4096 == 0))
        if i % 4096 == 0:
            print(split, "rank", i, flush=True)
    values = {k: torch.cat(v).numpy() for k, v in hist.items()}
    assert data.encode.sha(old) == data.evaluate.read(old.with_suffix(".json"))["npz_sha256"]
    with np.load(old) as ref:
        np.testing.assert_array_equal(idx, ref["query_index"])
        for key in ("actual", "average", "best"):
            np.testing.assert_allclose(out[key].flatten().cpu().numpy(), ref["support_" + key], rtol=0, atol=1e-6)
    misses = {k: int((val[:, 1] == 0).sum()) for k, val in values.items()}
    data.save("adjusted", split, hist, ql, gl, idx, cls, coverage, meta,
              {**study.sources(), **common.sources(Path(__file__), Path(negative_control.__file__))},
              dict(phase="full", b1_replay=err, reference=data.encode.sha(old), misses=misses, error=error),
              {"weight_" + k: v.flatten().cpu().numpy() for k, v in arms.items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=data.SPLITS)
    run(p.parse_args().split)
