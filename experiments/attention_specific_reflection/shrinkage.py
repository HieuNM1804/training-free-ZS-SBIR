"""Control for the hidden change of ridge strength when splitting attention."""

import argparse
from collections import defaultdict
from pathlib import Path

import torch
from torch.nn import functional as F

from experiments.attention_specific_reflection import anchors, study, visual
from experiments.layernorm_fiber import common
from tf_sbir.layernorm_fiber import Fiber
from tf_sbir.single_noun import NounMatch


data = common.data


def sources():
    return {**visual.sources(), **common.sources(Path(__file__), Path(visual.__file__))}


def operators(x):
    # All moments are on the fixed seen references. Compare an explicit
    # equal-trace floor, the old dimension-dependent floor, and Eq. 23 in
    # Chen et al. https://arxiv.org/pdf/0907.4698 . Centering costs one row.
    a = x.double().cpu()
    center = a.mean(0)
    a = a - center
    n, p = a.shape
    eig, u = torch.linalg.eigh(a.T @ a / n)
    e = eig.clamp_min(0)
    t, t2 = e.sum(), e.square().sum()
    rho = (((1 - 2 / p) * t2 + t.square()) /
           ((n - 2 / p) * (t2 - t.square() / p))).clamp(0., 1.)
    spectra = {"floor": e + t / 512, "old": e + e.mean(),
               "oas": (1 - rho) * e + rho * e.mean()}
    for tag, spectrum in spectra.items():
        if p == 512 and tag == "old":
            continue
        white = (u / spectrum.sqrt()) @ u.T
        yield tag, center.to(x), white.to(x), float(rho)


@torch.inference_mode()
def run(split):
    data.setup()
    q, g, ql, gl, paths, cls, coverage, idx, meta, err, cov = common.prepare(split, "pilot")
    fiber = Fiber(common.capture.reader())
    memory = NounMatch(data.ROOT / "baselines/text601_k8_sum", common.capture.reference()[0])
    study.populate(g, paths["photo"], split)
    study.populate(q, [paths["sketch"][j] for j in idx], split)
    lhs, _ = study.original(fiber, memory, q, "source")
    rhs, _ = study.original(fiber, memory, g, "target")
    bank = torch.load(anchors.FILE, weights_only=True, mmap=True)
    assert bank["signature"] == anchors.signature() and bank["bank"] == meta["bank_sha256"]
    ref, sketch, photo = [visual.panel(x, fiber.visual.proj)[0] for x in
                          ({k: v.cuda() for k, v in bank["fields"].items()}, q, g)]
    hist, check, oas = defaultdict(list), {}, {}
    for k in ("all", "heads", "copy", "shifted", "consensus"):
        for rule, mu, white, rho in operators(ref[k]):
            p, r = (F.normalize((x[k] - mu) @ white) for x in (sketch, photo))
            name = k + "/" + rule
            oas[k] = rho
            if k == "all" and rule == "floor":
                control = p[:32] @ r.T
            if k == "copy" and rule == "floor":
                check["duplication_similarity_error"] = float(((p[:32] @ r.T) - control).abs().max())
                assert check["duplication_similarity_error"] < 1e-5
            for i in range(0, len(ql), 64):
                sl = slice(i, i + 64)
                _, _, _, like = common.similarities(q, g, cov, sl)
                text = lhs["t"][sl] @ rhs["h"].T
                word = lhs["updated"][sl] @ rhs["lex"].T
                vis = p[sl] @ r.T
                score = word * (((text + vis) / 2) * like)
                hist[name].append(data.metric(score, ql[sl], gl, split, canonical=i == 0))
            print(name, float(100 * torch.cat(hist[name])[:, 0].mean()), flush=True)
    data.save("shrinkage", split, hist, ql, gl, idx, cls, coverage, meta, sources(),
              dict(phase="pilot", b1_replay=err, check=check, oas=oas))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=data.SPLITS)
    run(p.parse_args().split)
