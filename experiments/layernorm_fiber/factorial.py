"""Full Sketchy controls for the two roles and three sources of ranking evidence."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from experiments.layernorm_fiber import common, confirm, reflection, routes
from tf_sbir.layernorm_fiber import Fiber
from tf_sbir.single_noun import NounMatch

data = common.data


def sources():
    return {**reflection.sources(), **common.sources(Path(__file__))}


def table(x, fiber, memory, words, role):
    z, err = routes.tables(fiber, memory, x, words, role, "exchange")
    z["u"] = torch.cat([routes.candidate(fiber, c, m, "exchange")[0]
                        for c, m in zip(x["c"].split(128), x["m"].split(128), strict=True)])
    if role == "source":
        z["lex"] = z["updated"]
    return z, err


@torch.inference_mode()
def run(split):
    data.setup()
    q, g, ql, gl, _, classes, coverage, idx, meta, replay, cov = common.prepare(split, "full")
    assert (len(ql), len(gl)) == confirm.COUNTS[split]
    memory = NounMatch(data.ROOT / "baselines/text601_k8_sum", common.capture.reference()[0])
    fiber = Fiber(common.capture.reader())
    words = data.word_banks()
    qx, qe = table(q, fiber, memory, words["source"], "source")
    gx, ge = table(g, fiber, memory, words["target"], "target")
    historical = data.base.historical()
    for x in (q, qx):
        for k in (8, 601):
            x[f"B1-{k}"] = historical(memory.b1, x["u"], k, 30)
    hist = defaultdict(list)
    for i in range(0, len(ql), 64):
        sl = slice(i, i + 64)
        _, v, _, like = common.similarities(q, g, cov, sl)
        def add(name, raw):
            assert torch.isfinite(raw).all()
            hist[name].append(data.metric(raw, ql[sl], gl, split, canonical=i % 4096 == 0))
        add("patch", v)
        for key, left, right in (("native", q, g), ("both", qx, gx), ("sketch", qx, g), ("photo", q, gx)):
            text = left["t"][sl] @ right["h"].T
            mass = left["lex"][sl] @ right["lex"].T
            point = (text + v) / 2
            add(key + "/full", mass * (point * like))
            add(key + "/B2", left["u"][sl] @ right["u"].T)
            add(key + "/word", mass)
            if key not in ("native", "both"):
                continue
            for k in (8, 601):
                add(key + f"/B1-{k}", left[f"B1-{k}"][sl] @ right["u"].T)
            for variant, geometry in (("dual", text), ("point", point), ("visual", v)):
                if variant != "visual":
                    add(key + "/" + variant, geometry)
                add(key + "/word-" + variant, mass * geometry)
                if variant != "point":
                    add(key + "/word-" + variant + "-kl", mass * (geometry * like))
            add(key + "/point-kl", point * like)
            add(key + "/word-kl", mass * like)
        if i % 2048 == 0:
            print(split, i, len(hist), flush=True)
    errors = {}
    for prefix, name, field in (("reflection", "both/full", reflection.PRIMARY),
                                ("canonical", "native/full", "base")):
        f = data.OUT / f"{prefix}-{split}.npz"
        assert data.encode.sha(f) == data.evaluate.read(f.with_suffix(".json"))["npz_sha256"]
        with np.load(f) as old:
            np.testing.assert_array_equal(old["query_index"], idx)
            np.testing.assert_array_equal(old["class_id"], ql.numpy())
            errors[name] = float(np.abs(torch.cat(hist[name]).numpy() - old[field]).max())
            assert errors[name] < 1e-6, errors
    data.save("factorial", split, hist, ql, gl, idx, classes, coverage, meta, sources(),
              dict(phase="full", b1_replay=replay, invariance=max(qe, ge), error=errors,
                   protocol="Sketchy-only diagnostics; all original rows, same bank and metric."))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=data.SPLITS)
    run(parser.parse_args().split)
