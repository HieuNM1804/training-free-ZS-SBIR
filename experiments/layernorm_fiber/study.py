"""Controlled final-block intervention, with selection restricted to Sketchy."""

import argparse
from collections import defaultdict
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from experiments.layernorm_fiber import common
from tf_sbir import layernorm_fiber as model
from tf_sbir import visual_patch_nullspace as raw


data = common.data
SIDES = ("query", "photo", "both")
REFERENCES = ("carrier", "message")


def sources():
    return common.sources(Path(__file__), Path(model.__file__), Path(raw.__file__))


def measure(x, role, fiber, words, raw_null):
    stats = defaultdict(float)
    results = defaultdict(list)
    for i in range(0, len(x["c"]), 128):
        sl = slice(i, i + 128)
        carrier, message = x["c"][sl], x["m"][sl]
        h = carrier + message
        fixed = fiber.mlp(h)
        native = fiber.readout(h + fixed)
        direct = fiber.readout(h)
        def check(name, difference):
            stats[name] = max(stats[name], float(difference.abs().max()))
        def keep(tag, u):
            shift = 100 * ((u - x["u"][sl]) @ words.T)
            logp = x["lex"][sl].clamp_min(1e-35).log() + (.5 if role == "source" else 1.) * shift
            results[tag].append(logp.softmax(1))
            results[tag + "/image"].append(u)
        check("replay", F.normalize(native) - x["u"][sl])
        original = -raw.coordinates(message, raw_null)
        keep("raw", fiber.apply(h, fixed, original, "joint"))
        stats["raw_skip_change"] = max(stats["raw_skip_change"], float(
            (F.normalize(native) - fiber.apply(h, fixed, original, "skip")).norm(dim=1).max()))
        for ref, target in (("carrier", carrier), ("message", message)):
            shifts = model.orbit(h, target, fixed, fiber.basis)
            for control, delta in shifts.items():
                end = h + delta
                check("direct", fiber.readout(end) - direct)
                check("frozen", fiber.readout(end + fixed) - native)
                check("mean", end.mean(1) - h.mean(1))
                check("relative_norm", end.norm(dim=1) / h.norm(dim=1) - 1)
                check("matched_distance", (delta.norm(dim=1) - shifts["toward"].norm(dim=1)) / h.norm(dim=1))
                keep(ref + "/" + control, fiber.apply(h, fixed, delta, "joint"))
            keep(ref + "/mlp", fiber.apply(h, fixed, shifts["toward"], "mlp"))
    assert stats["direct"] < 1e-4 and stats["frozen"] < 1e-4, dict(stats)
    assert max(stats[k] for k in ("replay", "mean", "relative_norm", "matched_distance")) < 2e-5, dict(stats)
    return {k: torch.cat(v) for k, v in results.items()}, dict(stats)


def select():
    files = [data.OUT / f"fiber-pilot-{s}.json" for s in data.SPLITS]
    runs = list(map(data.evaluate.read, files))
    assert all(r["sources"] == sources() for r in runs)
    averages = {key: np.mean([r["scores"][key] for r in runs], axis=0).tolist()
                for key in runs[0]["scores"]}
    choices = {ref: max((side + "/" + ref + "/toward" for side in SIDES), key=lambda n: tuple(averages[n]))
               for ref in REFERENCES}
    primary = max(choices.values(), key=lambda k: tuple(averages[k]))
    data.encode.write_json(data.OUT / "plan.json", dict(choices=choices, primary=primary,
                           means=averages, sources=sources(), inputs=[data.encode.sha(f) for f in files]))
    print(primary, choices, averages[primary], flush=True)


@torch.inference_mode()
def run(split, phase):
    data.setup()
    start = time.monotonic()
    q, g, ql, gl, paths, cls, coverage, idx, meta, err, cov = common.prepare(split, phase)
    reader = common.capture.reader()
    fiber = model.Fiber(reader)
    _, raw_null = raw.subspaces(reader.visual.proj)
    words = data.word_banks()
    lq, eq = measure(q, "source", fiber, words["source"], raw_null)
    lg, eg = measure(g, "target", fiber, words["target"], raw_null)
    del reader, fiber
    tags = [side + "/" + ref + "/" + ctrl for side in SIDES for ref in REFERENCES
            for ctrl in ("toward", "matched", "away")]
    primary = None
    if phase == "full":
        plan = data.evaluate.read(data.OUT / "plan.json")
        assert plan["sources"] == sources()
        primary = plan["primary"]
        tags = [choice.rsplit("/", 1)[0] + "/" + ctrl for choice in plan["choices"].values()
                for ctrl in ("toward", "matched", "away", "mlp")]
    tags.append("both/raw")
    hist = defaultdict(list)
    for i in range(0, len(ql), 64):
        sl = slice(i, i + 64)
        b, v, word, like = common.similarities(q, g, cov, sl)
        geom = ((b + v) / 2) * like
        def put(name, score):
            hist[name].append(data.metric(score, ql[sl], gl, split, canonical=i % 4096 == 0))
        put("base", word * geom)
        put("image", q["u"][sl] @ g["u"].T)
        for tag in tags:
            side, change = tag.split("/", 1)
            left = q["lex"] if side == "photo" else lq[change]
            right = g["lex"] if side == "query" else lg[change]
            agree = left[sl] @ right.T
            put(tag, agree * geom)
            if tag == primary or phase == "pilot" and side == "both" and tag.endswith("/toward"):
                uq = q["u"] if side == "photo" else lq[change + "/image"]
                ug = g["u"] if side == "query" else lg[change + "/image"]
                put(tag + "/image", uq[sl] @ ug.T)
                put(tag + "/plain", agree * ((b + v) / 2))
        if i % 4096 == 0:
            print(split, i, round(time.monotonic() - start, 2), flush=True)
    vals = {k: torch.cat(v).numpy()[:, 0] for k, v in hist.items()}
    paired = {}
    for k in tags:
        if k.endswith("/toward"):
            for control in ("base", "both/raw", k.replace("toward", "matched"), k.replace("toward", "away")):
                paired[k + " vs " + control] = data.base.ci(vals[k], vals[control], ql.numpy())
    data.save("fiber-" + phase, split, hist, ql, gl, idx, cls, coverage, meta, sources(), {
        "phase": phase, "primary": primary, "paired_ci": paired, "b1_replay": err,
        "query_error": eq, "gallery_error": eg, "duration": time.monotonic() - start})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=(*data.SPLITS, "select"))
    parser.add_argument("--phase", default="pilot", choices=("pilot", "full"))
    args = parser.parse_args()
    if args.split == "select":
        select()
    else:
        run(args.split, args.phase)
