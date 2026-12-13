"""Compare CLS, MLP and attention paths through the final block of CLIP."""

import argparse
from collections import defaultdict
from pathlib import Path

import torch
from torch.nn import functional as F

from experiments.penultimate_cls_mediation import capture
from experiments.layernorm_fiber import common, reflection, routes
from tf_sbir.layernorm_fiber import Fiber
from tf_sbir.single_noun import NounMatch


data = common.data
PATHS = ("whole", "direct", "mlp", "attention", "carrier", "wrong")


def sources():
    return {**reflection.sources(), **common.sources(Path(__file__), Path(capture.__file__),
            Path(capture.method.__file__))}


def load(paths, split):
    lookup = {p: j for j, p in enumerate(paths)}
    assert len(lookup) == len(paths)
    sig = capture.signature()
    end = data.evaluate.read(capture.CACHE / split / "ready.json")["through_chunk"]
    out = {}
    done = set()
    for n in range(end):
        names = data.evaluate.read(capture.CACHE / f"chunk-{n:04}.json")
        pairs = [(i, lookup[p]) for i, p in enumerate(names) if p in lookup]
        if not pairs:
            continue
        pack = torch.load(capture.DEST / f"{n:04}.pt", weights_only=True, mmap=True)
        assert pack["signature"] == (sig, data.encode.rows_digest(names))
        src, dst = map(list, zip(*pairs))
        assert done.isdisjoint(dst)
        done.update(dst)
        for k, x in pack["fields"].items():
            if k not in out:
                out[k] = torch.empty((len(paths), x.shape[1]))
            out[k][dst] = x[src]
    assert len(done) == len(paths)
    return {k: x.cuda() for k, x in out.items()}


def features(x, u, memory, role):
    values = defaultdict(list)
    for j in range(0, len(u), 128):
        sl = slice(j, j + 128)
        if role == "sketch":
            offset = 100 * ((u[sl] - x["u"][sl]) @ memory.draw.T)
            prior = memory.prior(u[sl], 601, 10).float()
            local = x["mix"][sl].clamp_min(1e-35).log() + offset
            values["updated"].append((.5 * (local + prior.clamp_min(1e-35).log())).softmax(1))
            values["t"].append(F.normalize(memory.prior(u[sl], 601, 30).float() @ memory.dual_atoms))
        else:
            offset = 100 * ((u[sl] - x["u"][sl]) @ memory.photo.T)
            values["lex"].append((x["lex"][sl].clamp_min(1e-35).log() + offset).softmax(1))
            values["h"].append(F.normalize(u[sl] @ memory.white))
    return {k: torch.cat(items) for k, items in values.items()}


@torch.inference_mode()
def run(split):
    data.setup()
    q, g, ql, gl, paths, cls, coverage, idx, meta, err, cov = common.prepare(split, "pilot")
    fiber = Fiber(common.capture.reader())
    memory = NounMatch(data.ROOT / "baselines/text601_k8_sum", common.capture.reference()[0])
    lhs, _ = routes.tables(fiber, memory, q, memory.draw, "source", "exchange")
    rhs, _ = routes.tables(fiber, memory, g, memory.photo, "target", "exchange")
    x = load([paths["sketch"][i] for i in idx], split)
    y = load(paths["photo"], split)
    checks, hist = {}, defaultdict(list)
    for name, z, orig in (("sketch", x, q), ("photo", y, g)):
        checks[name] = dict(replay=float((z["base"] - orig["u"]).abs().max()),
                            changes=z["changes"].mean(0).tolist(),
                            logit={k: float((100 * ((z[k] - z["base"]) @
                                    (memory.draw if name == "sketch" else memory.photo).T)).std(1).mean())
                                   for k in PATHS})
        assert checks[name]["replay"] < 1e-4
    def evaluate(tag, a, b, changed=False):
        for i in range(0, len(ql), 64):
            sl = slice(i, i + 64)
            _, vis, _, like = common.similarities(q, g, cov, sl)
            if changed:
                vis = F.normalize((x["visual"][sl] - memory.pmu) @ memory.pwhite) @ gy.T
            word = a["updated"][sl] @ b["lex"].T
            text = a["t"][sl] @ b["h"].T
            score = word * (((text + vis) / 2) * like)
            hist[tag].append(data.metric(score, ql[sl], gl, split, canonical=i == 0))
    gy = F.normalize((y["visual"] - memory.pmu) @ memory.pwhite)
    evaluate("last", lhs, rhs)
    evaluate("native", {**q, "updated": q["lex"]}, g)
    for mode in PATHS:
        a, b = features(q, x[mode], memory, "sketch"), features(g, y[mode], memory, "photo")
        evaluate(mode + "/both", a, b)
        evaluate(mode + "/sketch", a, rhs)
        evaluate(mode + "/photo", lhs, b)
        if mode == "whole":
            evaluate("whole/including_visual", a, b, True)
        print(split, mode, float(torch.cat(hist[mode + "/both"])[:, 0].mean() * 100), flush=True)
    data.save("mediation", split, hist, ql, gl, idx, cls, coverage, meta, sources(),
              dict(phase="pilot", b1_replay=err, checks=checks))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=data.SPLITS)
    run(p.parse_args().split)
