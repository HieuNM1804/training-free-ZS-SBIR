"""Separate the MLP's angular and radial effects on the frozen word decoder."""

import argparse
from collections import defaultdict
from pathlib import Path

import torch
from torch.nn import functional as F

from experiments.layernorm_fiber import common, reflection, routes
from tf_sbir import single_noun
from tf_sbir.layernorm_fiber import Fiber, reject


data = common.data


def table(x, words, role, fiber, model):
    out = defaultdict(list)
    check = 0.
    for i in range(0, len(x["m"]), 128):
        sl = slice(i, i + 128)
        c, m = x["c"][sl], x["m"][sl]
        h = c + m
        fixed = fiber.mlp(h)
        normal = F.normalize(fixed @ fiber.basis)
        z = reject(h @ fiber.basis, normal)
        axis = F.normalize(reject(c @ fiber.basis, normal))
        step = -2 * reject(z, axis) @ fiber.basis.T
        delta = fiber.mlp(h + step) - fixed
        initial = h + fixed + step
        final = initial + delta
        old, new = fiber.readout(initial), fiber.readout(final)
        old_scale = (initial.var(1, correction=0, keepdim=True) + fiber.visual.ln_post.eps).sqrt()
        new_scale = (final.var(1, correction=0, keepdim=True) + fiber.visual.ln_post.eps).sqrt()
        value_delta = ((delta - delta.mean(1, keepdim=True)) * fiber.visual.ln_post.weight) @ fiber.visual.proj
        bias = fiber.visual.ln_post.bias @ fiber.visual.proj
        direct = value_delta / old_scale
        radial = (old + direct - bias) * (old_scale / new_scale - 1)
        check = max(check, float((old + direct + radial - new).abs().max()))
        assert check < 1e-4
        old_norm, new_norm = old.norm(dim=1, keepdim=True), new.norm(dim=1, keepdim=True)
        # An additive decomposition of the displacement in logit space.
        controls = {"base": old / old_norm, "joint": new / new_norm,
                    "value": (old + direct) / old_norm, "ln_scale": (old + radial) / old_norm,
                    "cos_scale": old / new_norm, "before_cos": new / old_norm,
                    "value_direction": F.normalize(old + direct)}
        for tag, image in controls.items():
            diff = 100 * ((image - x["u"][sl]) @ words.T)
            if role == "source":
                local = x["mix"][sl].clamp_min(1e-35).log() + diff
                prior = model.prior(image, 601, 10).float().clamp_min(1e-35).log()
                mass = (.5 * (local + prior)).softmax(1)
                point = F.normalize(model.prior(image, 601, 30).float() @ model.dual_atoms)
            else:
                mass = (x["lex"][sl].clamp_min(1e-35).log() + diff).softmax(1)
                point = F.normalize(image @ model.white)
            out[tag, "mass"].append(mass)
            out[tag, "point"].append(point)
    fields = {k: torch.cat(v) for k, v in out.items()}
    return fields, check


@torch.inference_mode()
def run(split):
    data.setup()
    q, g, ql, gl, paths, cls, coverage, idx, meta, err, cov = common.prepare(split, "pilot")
    fiber = Fiber(common.capture.reader())
    model = single_noun.NounMatch(data.ROOT / "baselines/text601_k8_sum", common.capture.reference()[0])
    words = data.word_banks()
    a, qe = table(q, words["source"], "source", fiber, model)
    b, ge = table(g, words["target"], "target", fiber, model)
    hist = defaultdict(list)
    for i in range(0, len(ql), 64):
        sl = slice(i, i + 64)
        _, v, _, like = common.similarities(q, g, cov, sl)
        for name, kind in a:
            if kind != "mass":
                continue
            for side in (("both",) if name == "joint" else ("query", "photo", "both")):
                query = "joint" if side == "photo" else name
                photo = "joint" if side == "query" else name
                agreement = a[query, "mass"][sl] @ b[photo, "mass"].T
                point = a[query, "point"][sl] @ b[photo, "point"].T
                score = agreement * ((v + point) / 2 * like)
                hist[name + "/" + side].append(data.metric(score, ql[sl], gl, split, canonical=i == 0))
    data.save("radial", split, hist, ql, gl, idx, cls, coverage, meta,
              {**reflection.sources(), **common.sources(Path(__file__))},
              dict(phase="pilot", diagnostic_only=True, reconstruction_error=max(qe, ge), b1_replay=err))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=data.SPLITS)
    run(parser.parse_args().split)
