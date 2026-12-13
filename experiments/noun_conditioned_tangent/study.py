"""Does independent visual evidence double count agreement on a single noun?"""

import argparse
from collections import defaultdict
from pathlib import Path

import torch
from torch.nn import functional as F

from experiments.layernorm_fiber import common, reflection, routes
from tf_sbir import noun_conditioned_tangent as method
from tf_sbir import single_noun
from tf_sbir.layernorm_fiber import Fiber


data = common.data


def sources():
    return {**reflection.sources(), **common.sources(Path(__file__), Path(method.__file__))}


@torch.inference_mode()
def run(split):
    data.setup()
    q, g, ql, gl, paths, cls, coverage, idx, meta, err, cov = common.prepare(split, "pilot")
    fiber = Fiber(common.capture.reader())
    bank, digest = common.capture.reference()
    assert digest == meta["bank_sha256"]
    memory = single_noun.NounMatch(data.ROOT / "baselines/text601_k8_sum", bank)
    words = data.word_banks()
    lhs, _ = routes.tables(fiber, memory, q, words["source"], "source", "exchange")
    rhs, _ = routes.tables(fiber, memory, g, words["target"], "target", "exchange")
    p, r = lhs["updated"], rhs["lex"]
    u, v = q["v"], g["v"]
    anchors = F.normalize((bank["patch"].cuda() - memory.pmu) @ memory.pwhite)
    probs = (100 * (bank["native"].cuda() @ words["target"].T)).softmax(1)
    frame, neff = method.axes(anchors, probs)
    permuted, _ = method.axes(anchors, probs.roll(971, 0))
    frames = {"actual": frame, "shuffled_words": frame.roll(301, 0), "shuffled_photos": permuted}
    worst = 0.
    for axes in frames.values():
        args = p[:4], r[:6], u[:4], v[:6], axes
        c, d = method.explicit(*args)
        worst = max(worst, float((method.residual_pair(*args) - c).abs().max()),
                    float((method.transport_pair(*args) - d).abs().max()))
    assert worst < 1e-5
    hist = defaultdict(list)
    for i in range(0, len(ql), 64):
        sl = slice(i, i + 64)
        _, vis, _, like = common.similarities(q, g, cov, sl)
        text = lhs["t"][sl] @ rhs["h"].T
        agreement = p[sl] @ r.T
        geom = (text + vis) / 2 * like
        def put(tag, score):
            hist[tag].append(data.metric(score, ql[sl], gl, split, canonical=i == 0))
        put("control", agreement * geom)
        put("control/no_density", agreement * ((text + vis) / 2))
        put("control/image", agreement * vis)
        put("control/lexical", agreement)
        put("control/no_b1_cosine", agreement * (vis * like))
        for name, axes in frames.items():
            args = p[sl], r, u[sl], v, axes
            corrected = method.residual_pair(*args)
            put(name + "/cosine", ((agreement * text + corrected) / 2) * like)
            put(name + "/image", corrected)
            raw = method.residual_pair(*args, normalize=False)
            put(name + "/subtract", ((agreement * text + raw) / 2) * like)
            sq = method.transport_pair(*args)
            expected = sq.clamp_min(0) / agreement.clamp_min(1e-20)
            # Gaussian likelihood at the common tangent pole replaces the
            # visual covariance factor. The two original cosines are unchanged.
            put(name + "/distance", agreement * ((text + vis) / 2) * (-.5 * expected).exp())
            if name == "actual":
                put("flat_distance", agreement * ((text + vis) / 2) * (vis - 1).exp())
    data.save("tangent", split, hist, ql, gl, idx, cls, coverage, meta, sources(),
              dict(phase="pilot", b1_replay=err, explicit_error=worst, effective_rows=neff.tolist()))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=data.SPLITS)
    run(p.parse_args().split)
