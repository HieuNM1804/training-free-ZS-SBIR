"""Does a matched hidden change need to reach the text query and photo geometry?"""

import argparse
from collections import defaultdict
from pathlib import Path

import torch
from torch.nn import functional as F

from experiments.layernorm_fiber import common, confirm
from tf_sbir import single_noun
from tf_sbir.layernorm_fiber import Fiber, orbit, reject

data = common.data


def candidate(fiber, c, m, mode):
    h = c + m
    frozen = fiber.mlp(h)
    normal = F.normalize(frozen @ fiber.basis)
    z = reject(h @ fiber.basis, normal)
    a = reject(c @ fiber.basis, normal)
    b = reject(m @ fiber.basis, normal)
    if mode == "carrier":
        step = orbit(h, c, frozen, fiber.basis)["toward"]
    elif mode == "orthogonal":
        target = reject(z, F.normalize(b))
        step = (F.normalize(target) * z.norm(dim=1, keepdim=True) - z) @ fiber.basis.T
    elif mode == "away":
        step = orbit(h, m, frozen, fiber.basis)["away"]
    elif mode == "exchange":
        # Remove the patch direction twice by reflecting z across the carrier axis.
        direction = F.normalize(a)
        step = -2 * reject(z, direction) @ fiber.basis.T
    else:
        raise ValueError(mode)
    check = max(float((fiber.readout(h + step) - fiber.readout(h)).abs().max()),
                float((fiber.readout(h + step + frozen) - fiber.readout(h + frozen)).abs().max()))
    assert check < 1e-4, check
    return fiber.apply(h, frozen, step, "joint"), check


def tables(fiber, model, x, words, role, mode):
    rows = defaultdict(list)
    worst = 0.
    for i in range(0, len(x["m"]), 128):
        sl = slice(i, i + 128)
        u, error = candidate(fiber, x["c"][sl], x["m"][sl], mode)
        worst = max(worst, error)
        offset = 100 * ((u - x["u"][sl]) @ words.T)
        prior = x["lex"][sl].clamp_min(1e-35).log()
        if role == "source":
            rows["lex"].append((prior + .5 * offset).softmax(1))
            p = model.prior(u, 601, 10).float()
            joint = x["mix"][sl].clamp_min(1e-35).log() + offset + p.clamp_min(1e-35).log()
            rows["updated"].append((.5 * joint).softmax(1))
            rows["t"].append(F.normalize(model.prior(u, 601, 30).float() @ model.dual_atoms))
        else:
            rows["lex"].append((prior + offset).softmax(1))
            rows["h"].append(F.normalize(u @ model.white))
    return {k: torch.cat(v) for k, v in rows.items()}, worst


@torch.inference_mode()
def run(split):
    data.setup()
    q, g, ql, gl, paths, cls, coverage, idx, meta, err, cov = common.prepare(split, "pilot")
    model = single_noun.NounMatch(data.ROOT / "baselines/text601_k8_sum", common.capture.reference()[0])
    fiber = Fiber(common.capture.reader())
    words = data.word_banks()
    hist, checks = defaultdict(list), {}
    for mode in ("carrier", "orthogonal", "away", "exchange"):
        query, qe = tables(fiber, model, q, words["source"], "source", mode)
        gallery, ge = tables(fiber, model, g, words["target"], "target", mode)
        checks[mode] = max(qe, ge)
        for i in range(0, len(ql), 64):
            sl = slice(i, i + 64)
            b, v, word, like = common.similarities(q, g, cov, sl)
            new_b = query["t"][sl] @ gallery["h"].T
            lex = query["lex"][sl] @ gallery["lex"].T
            updated = query["updated"][sl] @ gallery["lex"].T
            for name, mass, cosine in (("lex", lex, b), ("posterior", updated, b),
                                       ("geometry", lex, new_b), ("full", updated, new_b)):
                score = mass * ((v + cosine) / 2 * like)
                hist[mode + "/" + name].append(data.metric(score, ql[sl], gl, split, canonical=i == 0))
        print(split, mode, checks[mode], flush=True)
    data.save("routes-pilot", split, hist, ql, gl, idx, cls, coverage, meta,
              {**confirm.sources(), **common.sources(Path(__file__))},
              dict(phase="pilot", invariance=checks, b1_replay=err))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=data.SPLITS)
    run(parser.parse_args().split)
