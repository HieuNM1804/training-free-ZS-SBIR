"""Finite angular response on the same constrained CLS sphere, including reversed signs."""

import argparse
from collections import defaultdict
from pathlib import Path

import torch
from torch.nn import functional as F

from experiments.layernorm_fiber import common, reflection
from tf_sbir import single_noun
from tf_sbir.layernorm_fiber import Fiber, reject

data = common.data
STEPS = (-2, -1, 0, 1, 2, 3, 4)


def responses(fiber, carrier, message):
    h = carrier + message
    fixed = fiber.mlp(h)
    basis = fiber.basis
    normal = F.normalize(fixed @ basis)
    z = reject(h @ basis, normal)
    a = F.normalize(reject(carrier @ basis, normal))
    unit = F.normalize(z)
    tangent = reject(a, unit)
    theta = torch.atan2(tangent.norm(dim=1, keepdim=True), (unit * a).sum(1, keepdim=True))
    direction = F.normalize(tangent)
    for k in STEPS:
        angle = k * theta
        delta = ((angle.cos() - 1) * z + angle.sin() * z.norm(dim=1, keepdim=True) * direction) @ basis.T
        error = max(float((fiber.readout(x + delta) - fiber.readout(x)).abs().max()) for x in (h, h + fixed))
        assert error < 1e-4
        yield k, fiber.apply(h, fixed, delta, "joint"), angle, error


def tables(x, fiber, nouns, words, role):
    out, stats = defaultdict(list), defaultdict(list)
    maximum = 0.
    for i in range(0, len(x["m"]), 128):
        sl = slice(i, i + 128)
        for step, image, angle, error in responses(fiber, x["c"][sl], x["m"][sl]):
            maximum = max(maximum, error)
            change = 100 * ((image - x["u"][sl]) @ words.T)
            if role == "source":
                local = x["mix"][sl].clamp_min(1e-35).log() + change
                b1 = nouns.prior(image, 601, 10).float().clamp_min(1e-35).log()
                new = (.5 * (local + b1)).softmax(1)
                point = F.normalize(nouns.prior(image, 601, 30).float() @ nouns.dual_atoms)
            else:
                new = (x["lex"][sl].clamp_min(1e-35).log() + change).softmax(1)
                point = F.normalize(image @ nouns.white)
            out[step, "lex"].append(new)
            out[step, "point"].append(point)
            entropy = -(new * new.clamp_min(1e-35).log()).sum(1)
            flip = (x["lex"][sl].argmax(1) != new.argmax(1)).float()
            stats[step].append(torch.stack((angle[:, 0], entropy, flip), 1))
    return {k: torch.cat(v) for k, v in out.items()}, {
        "max_error": maximum, "angle_rad_entropy_flip": {k: torch.cat(v).double().mean(0).tolist() for k, v in stats.items()}}


@torch.inference_mode()
def run(split):
    data.setup()
    q, g, ql, gl, paths, cls, coverage, idx, meta, e, cov = common.prepare(split, "pilot")
    fiber = Fiber(common.capture.reader())
    nouns = single_noun.NounMatch(data.ROOT / "baselines/text601_k8_sum", common.capture.reference()[0])
    words = data.word_banks()
    left, qstat = tables(q, fiber, nouns, words["source"], "source")
    right, gstat = tables(g, fiber, nouns, words["target"], "target")
    hist = defaultdict(list)
    for i in range(0, len(ql), 64):
        sl = slice(i, i + 64)
        _, v, _, like = common.similarities(q, g, cov, sl)
        for k in STEPS:
            score = left[k, "lex"][sl] @ right[k, "lex"].T
            b = left[k, "point"][sl] @ right[k, "point"].T
            hist[str(k)].append(data.metric(score * ((b + v) / 2 * like), ql[sl], gl, split, canonical=i == 0))
    data.save("angular-pilot", split, hist, ql, gl, idx, cls, coverage, meta,
              {**reflection.sources(), **common.sources(Path(__file__))},
              dict(b1_replay=e, phase="pilot", query=qstat, photo=gstat))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=data.SPLITS)
    run(p.parse_args().split)
