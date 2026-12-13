"""Intervene on the uniform, shared and head-specific terms, one at a time."""

import argparse
from collections import defaultdict
from pathlib import Path

import torch
from torch.nn import functional as F

from experiments.attention_specific_reflection import capture
from experiments.layernorm_fiber import common, reflection, routes
from tf_sbir import attention_specific_reflection as method
from tf_sbir.layernorm_fiber import Fiber
from tf_sbir.single_noun import NounMatch


data = common.data
MODES = ("uniform", "selective", "common", "specific", "consensus", "misaligned")


def sources():
    return {**reflection.sources(), **common.sources(Path(__file__), Path(method.__file__),
           Path(capture.__file__), Path(capture.heads.__file__))}


def populate(g, paths, split):
    by_path = {p: j for j, p in enumerate(paths)}
    seen = set()
    stable = capture.signature()
    end = data.evaluate.read(capture.CACHE / split / "ready.json")["through_chunk"]
    for n in range(end):
        names = data.evaluate.read(capture.CACHE / f"chunk-{n:04}.json")
        pairs = [(i, by_path[p]) for i, p in enumerate(names) if p in by_path]
        if not pairs:
            continue
        batch = torch.load(capture.DEST / f"{n:04}.pt", weights_only=True, mmap=True)
        assert batch["signature"] == (stable, data.encode.rows_digest(names))
        assert batch["ids"] == list(range(len(names)))
        src, dst = map(list, zip(*pairs))
        assert seen.isdisjoint(dst)
        seen.update(dst)
        for k, v in batch["fields"].items():
            if k not in g:
                g[k] = torch.empty_like(g["m"])
            g[k][dst] = v[src].cuda()
    assert len(seen) == len(paths)


def images(fiber, memory, x, part, matched, role="photo"):
    values = defaultdict(list)
    worst = 0.
    for start in range(0, len(x["m"]), 128):
        sl = slice(start, start + 128)
        u, measure, err = method.reflect(fiber, x["c"][sl], x["m"][sl], part[sl], matched)
        worst = max(worst, float(err))
        values["measure"].append(measure)
        values["u"].append(u)
        if role == "photo":
            shift = 100 * ((u - x["u"][sl]) @ memory.photo.T)
            values["lex"].append((x["lex"][sl].clamp_min(1e-35).log() + shift).softmax(1))
            values["h"].append(F.normalize(u @ memory.white))
        else:
            shift = 100 * ((u - x["u"][sl]) @ memory.draw.T)
            prior = memory.prior(u, 601, 10).float()
            logit = x["mix"][sl].clamp_min(1e-35).log() + shift + prior.clamp_min(1e-35).log()
            values["updated"].append((.5 * logit).softmax(1))
            values["t"].append(F.normalize(memory.prior(u, 601, 30).float() @ memory.dual_atoms))
    assert worst < 1e-4
    result = {name: torch.cat(series) for name, series in values.items()}
    measure = result.pop("measure")
    return result, dict(max_error=worst, mean=measure.mean(0).tolist())


def original(fiber, memory, x, role):
    words = memory.draw if role == "source" else memory.photo
    t, worst = routes.tables(fiber, memory, x, words, role, "exchange")
    t["u"] = torch.cat([routes.candidate(fiber, c, m, "exchange")[0]
                       for c, m in zip(x["c"].split(128), x["m"].split(128), strict=True)])
    return t, {"max_error": worst}


@torch.inference_mode()
def run(split):
    data.setup()
    q, g, ql, gl, paths, cls, coverage, idx, meta, err, cov = common.prepare(split, "pilot")
    fiber = Fiber(common.capture.reader())
    memory = NounMatch(data.ROOT / "baselines/text601_k8_sum", common.capture.reference()[0])
    populate(g, paths["photo"], split)
    populate(q, [paths["sketch"][j] for j in idx], split)
    lhs, qcheck = original(fiber, memory, q, "source")
    rhs, gcheck = original(fiber, memory, g, "target")
    hist, checks = defaultdict(list), {"left": qcheck, "right": gcheck}
    def test(key, a, b):
        for i in range(0, len(ql), 64):
            sl = slice(i, i + 64)
            _, v, _, like = common.similarities(q, g, cov, sl)
            word = a["updated"][sl] @ b["lex"].T
            point = (a["t"][sl] @ b["h"].T + v) / 2
            score = word * (point * like)
            hist[key].append(data.metric(score, ql[sl], gl, split, canonical=i == 0))
            if not key.startswith("sketch/"):
                b2 = q["u"][sl] @ b["u"].T
            else:
                b2 = a["u"][sl] @ g["u"].T
            hist[key + "/B2"].append(data.metric(b2, ql[sl], gl, split, canonical=i == 0))
    test("control", lhs, rhs)
    test("sketch/all", lhs, rhs)
    test("photo/native", lhs, g)
    test("sketch/native", {**q, "updated": q["lex"]}, rhs)
    for side, x in (("photo", g), ("sketch", q)):
        pieces = method.components(x)
        for k in MODES:
            for matched in (False, True):
                name = side + "/" + k + ("/equal" if matched else "")
                v, checks[name] = images(fiber, memory, x, pieces[k], matched, side)
                test(name, lhs if side == "photo" else v, v if side == "photo" else rhs)
            print(side, k, float(100 * torch.cat(hist[name])[:, 0].mean()), flush=True)
    data.save("contrast-pilot", split, hist, ql, gl, idx, cls, coverage, meta, sources(),
              dict(phase="pilot", b1_replay=err, checks=checks, b2="change only named side, control = photo"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=data.SPLITS)
    run(p.parse_args().split)
