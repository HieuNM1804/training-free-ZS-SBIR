"""Test frozen MLP key retrieval at a fixed intervention angle, on Sketchy only."""

import argparse
from collections import defaultdict
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from experiments.layernorm_fiber import common
from tf_sbir import fiber_key_retrieval as method
from tf_sbir import layernorm_fiber as sphere

data = common.data


def read(x, reader, words, role):
    hist = defaultdict(list)
    checks = defaultdict(float)
    for i in range(0, len(x["u"]), 128):
        sl = slice(i, i + 128)
        c, m = x["c"][sl], x["m"][sl]
        h = c + m
        fixed = reader.mlp(h)
        old = reader.readout(h + fixed)
        # Use only a frozen, image-specific text descriptor in the lexical arm.
        address = x["b1_unit"][sl] if role == "source" else x["p"][sl] @ words
        for k, step in reader.directions(c, m, address):
            if k == "carrier":
                reference = step.norm(dim=1)
            error = (step.norm(dim=1) - reference).abs() / h.norm(dim=1)
            checks["relative_chord"] = max(checks["relative_chord"], float(error.max()))
            checks["frozen"] = max(checks["frozen"], float((reader.readout(h + step + fixed) - old).abs().max()))
            checks["direct"] = max(checks["direct"], float((reader.readout(h + step) - reader.readout(h)).abs().max()))
            image = reader.apply(h, fixed, step, "joint")
            scale = 50 if role == "source" else 100
            logp = x["lex"][sl].clamp_min(1e-35).log() + scale * ((image - x["u"][sl]) @ words.T)
            hist[k].append(logp.softmax(1))
            if not k.endswith("_wrong"):
                hist[k + "/direct"].append(image)
    assert max(checks.values()) < 1e-4, checks
    return {k: torch.cat(v) for k, v in hist.items()}, dict(checks)


@torch.inference_mode()
def run(split):
    data.setup()
    start = time.monotonic()
    q, g, ql, gl, paths, cls, covg, idx, meta, err, cov = common.prepare(split, "pilot")
    reader = method.ReverseMemory(common.capture.reader())
    words = data.word_banks()
    lhs, qe = read(q, reader, words["source"], "source")
    rhs, ge = read(g, reader, words["target"], "target")
    hist = defaultdict(list)
    for i in range(0, len(ql), 64):
        sl = slice(i, i + 64)
        b, v, word, like = common.similarities(q, g, cov, sl)
        geom = (b + v) / 2 * like
        def put(tag, score):
            hist[tag].append(data.metric(score, ql[sl], gl, split, canonical=i % 512 == 0))
        put("base", word * geom)
        put("native", q["u"][sl] @ g["u"].T)
        for key, left in lhs.items():
            if key.endswith("/direct"):
                put(key, left[sl] @ rhs[key].T)
                continue
            put(key + "/both", (left[sl] @ rhs[key].T) * geom)
            if key != "carrier":
                put(key + "/query", (left[sl] @ g["lex"].T) * geom)
                put(key + "/photo", (q["lex"][sl] @ rhs[key].T) * geom)
    sources = common.sources(Path(__file__), Path(method.__file__), Path(sphere.__file__))
    data.save("memory", split, hist, ql, gl, idx, cls, covg, meta, sources,
              dict(phase="pilot", query=qe, photo=ge, b1_replay=err, seconds=time.monotonic() - start))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=data.SPLITS)
    run(parser.parse_args().split)
