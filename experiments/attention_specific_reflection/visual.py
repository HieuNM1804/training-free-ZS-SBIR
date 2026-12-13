"""Measure what is lost when adding spatially uniform and selective patch values."""

import argparse
from collections import defaultdict
from pathlib import Path

import torch
from torch.nn import functional as F

from experiments.attention_specific_reflection import anchors, study
from experiments.layernorm_fiber import common
from tf_sbir import attention_specific_reflection as method
from tf_sbir.layernorm_fiber import Fiber
from tf_sbir.single_noun import NounMatch, geometry


data = common.data


def sources():
    return {**study.sources(), **common.sources(Path(__file__), Path(anchors.__file__), Path(anchors.bank.__file__))}


def panel(x, proj):
    # Preserve the relative channel magnitudes and fix the scale by the *original* sum.
    a = method.components(x)
    v = {k: z @ proj for k, z in a.items()}
    norm = v["all"].norm(dim=1, keepdim=True).clamp_min(1e-12)
    w = {k: z / norm for k, z in v.items()}
    split = {"split": ["uniform", "selective"], "heads": ["consensus", "specific"],
             "three": ["uniform", "common", "specific"]}
    out = {k: F.normalize(v[k]) for k in ("all", "uniform", "selective", "consensus", "specific")}
    out.update({k: torch.cat([w[z] for z in keys], dim=1) for k, keys in split.items()})
    out["shifted"] = torch.cat([w["all"] - w["misaligned"], w["misaligned"]], dim=1)
    out["copy"] = torch.cat((w["all"], w["all"]), dim=1)
    gap = (w["all"] - sum(w[k] for k in split["three"])).abs().max()
    assert gap < 1e-4, gap
    return out, float(gap)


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
    ref, ra = panel({k: v.cuda() for k, v in bank["fields"].items()}, fiber.visual.proj)
    sketch, qa = panel(q, fiber.visual.proj)
    photo, ga = panel(g, fiber.visual.proj)
    hist, check = defaultdict(list), {}
    for name in ("baseline", *ref):
        if name == "baseline":
            p, r = q["v"], g["v"]
        else:
            mean, white, _ = geometry(ref[name])
            p, r = (F.normalize((x[name] - mean) @ white) for x in (sketch, photo))
            if name == "all":
                check["patch"] = max(float((p - q["v"]).abs().max()), float((r - g["v"]).abs().max()))
                assert check["patch"] < 1e-4
        for i in range(0, len(ql), 64):
            sl = slice(i, i + 64)
            _, _, _, like = common.similarities(q, g, cov, sl)
            text = lhs["t"][sl] @ rhs["h"].T
            word = lhs["updated"][sl] @ rhs["lex"].T
            vis = p[sl] @ r.T
            score = word * (((text + vis) / 2) * like)
            for key, val in ((name, score), (name + "/visual", vis)):
                hist[key].append(data.metric(val, ql[sl], gl, split, canonical=i == 0))
        print(name, float(100 * torch.cat(hist[name])[:, 0].mean()), flush=True)
    check["copy"] = float((torch.cat(hist["all"]) - torch.cat(hist["copy"])).abs().mean())
    check["reconstruct"] = max(qa, ga, ra)
    data.save("contrast-visual", split, hist, ql, gl, idx, cls, coverage, meta, sources(),
              dict(phase="pilot", b1_replay=err, check=check))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=data.SPLITS)
    run(p.parse_args().split)
