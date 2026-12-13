"""Measure how intervening on the order of local word pooling affects retrieval."""

import argparse
from collections import defaultdict
from pathlib import Path

import torch

from experiments.layernorm_fiber import common, reflection, routes
from tf_sbir import local_lexical_agreement as method
from tf_sbir import patch_logit_evidence as evidence
from tf_sbir.data import CLIP_MEAN, CLIP_STD, threaded_batches
from tf_sbir.layernorm_fiber import Fiber
from tf_sbir.single_noun import NounMatch


data = common.data


def sources():
    return {**reflection.sources(), **common.sources(Path(__file__), Path(method.__file__))}


def pool(q, paths, reader, fiber, memory):
    features = defaultdict(list)
    mean = torch.tensor(CLIP_MEAN, device="cuda")[:, None, None]
    sd = torch.tensor(CLIP_STD, device="cuda")[:, None, None]
    steps = data.encode.Pixels(common.capture.CACHE / "pixels", paths)
    pos, error = 0, 0.
    for b in threaded_batches(steps, 48, 2, True):
        x = b.cuda(non_blocking=True).permute(0, 3, 1, 2).contiguous().float() / 255
        _, u, delta, raw, decomposition = evidence.decompose(reader, (x - mean) / sd)
        sl = slice(pos, pos + len(x))
        v, _ = routes.candidate(fiber, q["c"][sl], q["m"][sl], "exchange")
        p = memory.prior(v, 601, 10).float()
        result, check = method.local(u, v, p, delta, raw, memory.draw)
        error = max(error, float(check), float(decomposition), float((u - q["u"][sl]).abs().max()))
        for k, val in result.items():
            features[k].append(val)
        pos += len(x)
    assert error < 1e-4 and pos == len(paths), error
    return {k: torch.cat(v) for k, v in features.items()}, error


@torch.inference_mode()
def run(split):
    data.setup()
    q, g, ql, gl, paths, cls, coverage, idx, meta, err, cov = common.prepare(split, "pilot")
    reader = common.capture.reader()
    fiber = Fiber(reader)
    memory = NounMatch(data.ROOT / "baselines/text601_k8_sum", common.capture.reference()[0])
    a, _ = routes.tables(fiber, memory, q, memory.draw, "source", "exchange")
    b, _ = routes.tables(fiber, memory, g, memory.photo, "target", "exchange")
    probs, error = pool(q, [paths["sketch"][i] for i in idx], reader, fiber, memory)
    probs["control"] = a["updated"]
    replay = float((probs["replay"] - probs["control"]).abs().max())
    assert replay < 1e-4
    hist = defaultdict(list)
    for i in range(0, len(ql), 64):
        sl = slice(i, i + 64)
        _, vis, _, like = common.similarities(q, g, cov, sl)
        cosine = a["t"][sl] @ b["h"].T
        geom = ((cosine + vis) / 2) * like
        for k, p in probs.items():
            word = p[sl] @ b["lex"].T
            hist[k].append(data.metric(word * geom, ql[sl], gl, split, canonical=i == 0))
        if i % 256 == 0:
            print(split, i, replay, error, flush=True)
    data.save("local", split, hist, ql, gl, idx, cls, coverage, meta, sources(),
              dict(phase="pilot", b1_replay=err, error=error, replay=replay,
                   change={k: float((p.argmax(1) != probs["control"].argmax(1)).float().mean())
                           for k, p in probs.items()}))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=data.SPLITS)
    run(p.parse_args().split)
