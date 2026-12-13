"""Test whether a fixed shift estimated on seen photos can explain the last-MLP effect."""

import argparse
from collections import defaultdict
from pathlib import Path

import torch
from torch.nn import functional as F

from experiments.fixed_photo_reference import bank
from experiments.layernorm_fiber import common, reflection, routes
from tf_sbir import centered_mlp_response as method
from tf_sbir.layernorm_fiber import Fiber
from tf_sbir.single_noun import NounMatch


data = common.data


def sources():
    return {**reflection.sources(), **common.sources(Path(__file__), Path(method.__file__), Path(bank.__file__))}


def observed(fiber, x):
    return torch.cat([routes.candidate(fiber, c, m, "exchange")[0]
                      for c, m in zip(x["c"].split(128), x["m"].split(128), strict=True)])


def fixed_shift(fiber, memory, digest):
    cache = common.capture.CACHE
    rows = data.evaluate.read(cache / "seen/rows.json")
    assert data.encode.rows_digest(rows) == bank.SEEN
    paths = [p for p in rows if p.split("/")[1] == "photo"]
    assert len(paths) == 4096 and [bank.row_id(p) for p in paths] == memory["ids"]
    through = data.evaluate.read(cache / "seen/ready.json")["through_chunk"]
    ref = common.load(paths, through, digest)
    v = observed(fiber, {k: ref[k].cuda() for k in ("c", "m")})
    d = v - memory["native"].cuda()
    shift = d.double().mean(0, keepdim=True).float()
    return shift, dict(norm=float(shift.norm()), halves=float(F.cosine_similarity(
              d[::2].mean(0, keepdim=True), d[1::2].mean(0, keepdim=True))), rows=len(paths))


def features(x, u, model, is_query):
    words = model.draw if is_query else model.photo
    shift = 100 * ((u - x["u"]) @ words.T)
    if is_query:
        result = defaultdict(list)
        for i in range(0, len(u), 128):
            sl = slice(i, i + 128)
            votes = model.prior(u[sl], 601, 10).float()
            t = F.normalize(model.prior(u[sl], 601, 30).float() @ model.dual_atoms)
            local = x["mix"][sl].clamp_min(1e-35).log() + shift[sl]
            result["lex"].append((.5 * (local + votes.clamp_min(1e-35).log())).softmax(1))
            result["point"].append(t)
        return {k: torch.cat(v) for k, v in result.items()}
    return {"lex": (x["lex"].clamp_min(1e-35).log() + shift).softmax(1), "point": F.normalize(u @ model.white)}


@torch.inference_mode()
def run(split):
    data.setup()
    q, g, ql, gl, paths, cls, coverage, idx, meta, err, cov = common.prepare(split, "pilot")
    fiber = Fiber(common.capture.reader())
    ref, digest = common.capture.reference()
    model = NounMatch(data.ROOT / "baselines/text601_k8_sum", ref)
    shift, checks = fixed_shift(fiber, ref, digest)
    vq, vg = observed(fiber, q), observed(fiber, g)
    checks["sketch"] = method.measurements(q["u"], vq, shift, model.draw)
    checks["photo"] = method.measurements(g["u"], vg, shift, model.photo)
    hist = defaultdict(list)
    a, b = features(q, vq, model, True), features(g, vg, model, False)
    for side, x, v in (("photo", g, vg), ("sketch", q, vq)):
        for name, u in method.interventions(x["u"], v, shift).items():
            dx = features(x, u, model, side == "sketch")
            left, right = (a, dx) if side == "photo" else (dx, b)
            for i in range(0, len(ql), 64):
                sl = slice(i, i + 64)
                _, visual, _, like = common.similarities(q, g, cov, sl)
                text = left["point"][sl] @ right["point"].T
                agreement = left["lex"][sl] @ right["lex"].T
                val = agreement * (((text + visual) / 2) * like)
                key = side + "/" + name
                hist[key].append(data.metric(val, ql[sl], gl, split, canonical=i == 0))
                if name in ("native", "reflect", "constant", "residual", "matched-mean", "matched-residual"):
                    # Unnormalized unit offsets here serve only as score diagnostics.
                    direct = q["u"][sl] @ u.T if side == "photo" else u[sl] @ g["u"].T
                    hist[key + "/direct"].append(data.metric(direct, ql[sl], gl, split, canonical=i == 0))
            print(key, float(100 * torch.cat(hist[key])[:, 0].mean()), flush=True)
    data.save("centered", split, hist, ql, gl, idx, cls, coverage, meta, sources(),
              dict(phase="pilot", b1_replay=err, checks=checks))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=data.SPLITS)
    run(p.parse_args().split)
