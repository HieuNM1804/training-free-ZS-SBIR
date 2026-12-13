"""Angular dose response and entropy-matched tests. Sketchy selection only."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.layernorm_fiber import common, reflection, response
from tf_sbir import lexical_rank_calibration, single_noun
from tf_sbir.layernorm_fiber import Fiber, reject


data = common.data
PRIMARY = "triple"
LOCK = data.OUT / "angle-lock.json"


def sources():
    return {**reflection.sources(), **common.sources(Path(__file__), Path(response.__file__),
                                                     Path(lexical_rank_calibration.__file__))}


def pilot():
    files = [data.OUT / f"angular-pilot-{s}.json" for s in data.SPLITS]
    runs = list(map(data.evaluate.read, files))
    assert all(r["sources"].items() <= sources().items() for r in runs)
    avg = {n: np.mean([r["scores"][n] for r in runs], axis=0).tolist() for n in runs[0]["scores"]}
    assert max(avg, key=lambda k: tuple(avg[k])) == "3"
    return [data.encode.sha(f) for f in files]


def endpoints(fiber, c, m, controls):
    h = c + m
    fixed = fiber.mlp(h)
    basis = fiber.basis
    normal = F.normalize(fixed @ basis)
    z = reject(h @ basis, normal)
    a = F.normalize(reject(c @ basis, normal))
    unit = F.normalize(z)
    tangent = reject(a, unit)
    theta = torch.atan2(tangent.norm(dim=1, keepdim=True), (unit * a).sum(1, keepdim=True))
    direction = F.normalize(tangent)
    radius = z.norm(dim=1, keepdim=True)
    turns = {"reflect": (2 * theta, direction), "triple": (3 * theta, direction)}
    if controls:
        wrong = F.normalize(reject(reject(reject(direction.roll(73, 1), normal), unit), direction))
        turns.update(quarter=(torch.full_like(theta, torch.pi / 2), direction), matched=(3 * theta, wrong),
                     reverse=(-3 * theta, direction))
    for name, (angle, path) in turns.items():
        d = ((angle.cos() - 1) * z + angle.sin() * radius * path) @ basis.T
        error = max(float((fiber.readout(x + d) - fiber.readout(x)).abs().max()) for x in (h, h + fixed))
        assert error < 1e-4
        yield name, fiber.apply(h, fixed, d, "joint"), error


def representations(x, role, words, fiber, model, controls):
    outputs = defaultdict(list)
    maximum = 0.
    for i in range(0, len(x["m"]), 128):
        sl = slice(i, i + 128)
        for key, u, error in endpoints(fiber, x["c"][sl], x["m"][sl], controls):
            maximum = max(maximum, error)
            change = 100 * ((u - x["u"][sl]) @ words.T)
            if role == "source":
                names = model.prior(u, 601, 10).float()
                local = x["mix"][sl].clamp_min(1e-35).log() + change
                lex = (.5 * (local + names.clamp_min(1e-35).log())).softmax(1)
                vector = F.normalize(model.prior(u, 601, 30).float() @ model.dual_atoms)
            else:
                lex = (x["lex"][sl].clamp_min(1e-35).log() + change).softmax(1)
                vector = F.normalize(u @ model.white)
            outputs[key, "lex"].append(lex)
            outputs[key, "vector"].append(vector)
    out = {k: torch.cat(v) for k, v in outputs.items()}
    if controls:
        out["entropy", "lex"] = lexical_rank_calibration.equal_entropy(x["lex"], out[PRIMARY, "lex"])
        out["entropy", "vector"] = x["t"] if role == "source" else x["h"]
    return out, maximum


@torch.inference_mode()
def run(split):
    data.setup()
    q, g, ql, gl, paths, cls, coverage, idx, meta, err, cov = common.prepare(split, "full")
    fiber = Fiber(common.capture.reader())
    model = single_noun.NounMatch(data.ROOT / "baselines/text601_k8_sum", common.capture.reference()[0])
    words = data.word_banks()
    a, ea = representations(q, "source", words["source"], fiber, model, True)
    b, eb = representations(g, "target", words["target"], fiber, model, True)
    hist = defaultdict(list)
    mk, pk = (200, 200) if split == "sketchy_2" else (0, 100)
    for i in range(0, len(ql), 64):
        sl = slice(i, i + 64)
        _, v, _, like = common.similarities(q, g, cov, sl)
        for name, field in a:
            if field != "lex":
                continue
            agree = a[name, field][sl] @ b[name, field].T
            text = a[name, "vector"][sl] @ b[name, "vector"].T
            score = agree * ((text + v) / 2 * like)
            if name == PRIMARY:
                values = data.evaluate.evaluate_batch(list(zip(score.cpu(), ql[sl], strict=True)), gl, mk, pk)
            else:
                values = data.metric(score, ql[sl], gl, split, canonical=i % 4096 == 0)
            hist[name].append(values)
        if i % 4096 == 0:
            print(split, i, ea, eb, flush=True)
    a = {k: torch.cat(v).numpy()[:, 0] for k, v in hist.items()}
    ci = {k: data.base.ci(a[PRIMARY], v, ql.numpy()) for k, v in a.items() if k != PRIMARY}
    data.save("angles", split, hist, ql, gl, idx, cls, coverage, meta, sources(),
              dict(primary=PRIMARY, pilot=pilot(), b1_replay=err, max_error=max(ea, eb), paired_ci=ci))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=data.SPLITS)
    run(p.parse_args().split)
