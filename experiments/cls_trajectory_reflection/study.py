"""Use a single CLS snapshot to define the axis of the constrained reflection."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.cls_trajectory_reflection import capture
from experiments.layernorm_fiber import common, reflection
from tf_sbir import single_noun
from tf_sbir.layernorm_fiber import Fiber, reject


data = common.data
LAYERS = ("3", "6", "9", "10", "11")
SIDES = ("query", "photo", "both")


def sources():
    return {**reflection.sources(), **common.sources(Path(capture.__file__), Path(__file__))}


def history(paths, through):
    index = {p: i for i, p in enumerate(paths)}
    assert len(index) == len(paths)
    values = torch.empty(len(paths), len(LAYERS), 768)
    seen = set()
    sig = capture.signature()
    for n in range(through):
        rows = data.evaluate.read(capture.CACHE / f"chunk-{n:04}.json")
        pairs = [(j, index[p]) for j, p in enumerate(rows) if p in index]
        if not pairs:
            continue
        pack = torch.load(capture.DEST / f"{n:04}.pt", mmap=True, weights_only=True)
        assert pack["signature"] == (sig, data.encode.rows_digest(rows))
        src, dst = map(list, zip(*pairs))
        assert seen.isdisjoint(dst)
        values[dst] = pack["hidden"][src]
        seen.update(dst)
    assert len(seen) == len(paths)
    return values


def read(x, role, words, memory, fiber, states, layers):
    tables = defaultdict(list)
    angle = defaultdict(list)
    maximum = 0.
    for i in range(0, len(x["m"]), 128):
        sl = slice(i, i + 128)
        c, m = x["c"][sl], x["m"][sl]
        h = c + m
        fixed = fiber.mlp(h)
        normal = F.normalize(fixed @ fiber.basis)
        z = reject(h @ fiber.basis, normal)
        for layer in layers:
            target = c if layer == "carrier" else states[sl, LAYERS.index(layer)].cuda()
            axis = F.normalize(reject(target @ fiber.basis, normal))
            step = -2 * reject(z, axis) @ fiber.basis.T
            angle[layer].append(F.cosine_similarity(h, h + step).clamp(-1, 1).acos())
            for endpoint in (h, h + fixed):
                diff = float((fiber.readout(endpoint + step) - fiber.readout(endpoint)).abs().max())
                maximum = max(maximum, diff)
            assert maximum < 1e-4
            u = fiber.apply(h, fixed, step, "joint")
            shift = 100 * ((u - x["u"][sl]) @ words.T)
            if role == "source":
                prior = memory.prior(u, 601, 10).float().clamp_min(1e-35).log()
                local = x["mix"][sl].clamp_min(1e-35).log() + shift
                mass = (.5 * (local + prior)).softmax(1)
                point = F.normalize(memory.prior(u, 601, 30).float() @ memory.dual_atoms)
            else:
                mass = (x["lex"][sl].clamp_min(1e-35).log() + shift).softmax(1)
                point = F.normalize(u @ memory.white)
            tables[layer, "mass"].append(mass)
            tables[layer, "point"].append(point)
    return {k: torch.cat(v) for k, v in tables.items()}, {
        "maximum_error": maximum, "mean_radians": {k: float(torch.cat(v).mean()) for k, v in angle.items()}}


def select():
    paths = [data.OUT / f"pilot-{s}.json" for s in data.SPLITS]
    rows = list(map(data.evaluate.read, paths))
    assert all(r["sources"] == sources() for r in rows)
    means = {k: np.mean([r["scores"][k] for r in rows], axis=0).tolist() for k in rows[0]["scores"]}
    choices = {side: max((side + "/" + n for n in LAYERS), key=lambda k: tuple(means[k])) for side in SIDES}
    primary = max(choices.values(), key=lambda k: tuple(means[k]))
    data.encode.write_json(data.OUT / "plan.json", dict(primary=primary, means=means, choices=choices,
                           inputs=[data.encode.sha(f) for f in paths], sources=sources()))
    print(primary, means[primary], means["carrier"], flush=True)


@torch.inference_mode()
def run(split, phase):
    data.setup()
    q, g, ql, gl, paths, cls, coverage, idx, meta, err, cov = common.prepare(split, phase)
    fiber = Fiber(common.capture.reader())
    memory = single_noun.NounMatch(data.ROOT / "baselines/text601_k8_sum", common.capture.reference()[0])
    words = data.word_banks()
    through = data.evaluate.read(capture.CACHE / split / "ready.json")["through_chunk"]
    primary = None
    settings = [s + "/" + n for s in SIDES for n in LAYERS]
    if phase == "full":
        plan = data.evaluate.read(data.OUT / "plan.json")
        assert plan["sources"] == sources()
        primary = plan["primary"]
        settings = list(dict.fromkeys([*plan["choices"].values(), "both/11"]))
    layers = ["carrier", *sorted({s.split("/")[1] for s in settings})]
    qh = history([paths["sketch"][j] for j in idx], through)
    gh = history(paths["photo"], through)
    left, qe = read(q, "source", words["source"], memory, fiber, qh, layers)
    right, ge = read(g, "target", words["target"], memory, fiber, gh, layers)
    hist = defaultdict(list)
    for i in range(0, len(ql), 64):
        sl = slice(i, i + 64)
        _, v, _, like = common.similarities(q, g, cov, sl)
        for name in ["carrier", *settings]:
            side, depth = ("both", "carrier") if name == "carrier" else name.split("/")
            query = "carrier" if side == "photo" else depth
            photo = "carrier" if side == "query" else depth
            mass = left[query, "mass"][sl] @ right[photo, "mass"].T
            point = left[query, "point"][sl] @ right[photo, "point"].T
            score = mass * ((point + v) / 2 * like)
            hist[name].append(data.metric(score, ql[sl], gl, split, canonical=i % 4096 == 0))
        if i % 4096 == 0:
            print(split, phase, i, flush=True)
    a = {k: torch.cat(v).numpy()[:, 0] for k, v in hist.items()}
    paired = {k: data.base.ci(v, a["carrier"], ql.numpy()) for k, v in a.items() if k != "carrier"}
    data.save(phase, split, hist, ql, gl, idx, cls, coverage, meta, sources(),
              dict(phase=phase, primary=primary, query=qe, photo=ge, b1_replay=err, paired_ci=paired))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=(*data.SPLITS, "select"))
    p.add_argument("--phase", choices=("pilot", "full"), default="pilot")
    args = p.parse_args()
    if args.action == "select":
        select()
    else:
        run(args.action, args.phase)
