"""Diagnostic only. Preserve both score marginals within every photo class."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from experiments.layernorm_fiber import common, routes
from experiments.local_lexical_agreement import full, study
from tf_sbir import photo_error_coupling as model
from tf_sbir.layernorm_fiber import Fiber
from tf_sbir.single_noun import NounMatch


data = common.data


def sources():
    return {**full.sources(), **common.sources(Path(__file__), Path(model.__file__))}


def contrast(geom, word, labels, groups, gl, k, draws):
    # The real ranking is fixed before labels enter the diagnostic.
    real = geom.double() * word.double()
    correct = labels[:, None] == gl[None]
    best = real.masked_fill(~correct, -torch.inf).max(1).values
    actual = ((real > best[:, None]) & ~correct).sum(1)
    mean = torch.zeros_like(best)
    variance = torch.zeros_like(best)
    for c, indices in enumerate(groups):
        m, v = model.moments(geom[:, indices], word[:, indices], best)
        mask = labels != c
        mean += m * mask
        variance += v * mask
    lower = model.lower_bound(mean, variance, k)
    observed = []
    # Reuse the same permutations for both variants. Each draw acts on every
    # row of a class and has no dependence on the rankings or the query.
    for perm in draws:
        x = geom.double() * word[:, perm].double()
        observed.append(((x > best[:, None]) & ~correct).sum(1))
    sampled = torch.stack(observed, 1)
    return torch.stack((actual, mean, variance, lower, best), 1).cpu().numpy(), sampled.int().cpu().numpy()


@torch.inference_mode()
def run(split):
    data.setup()
    q, g, ql, gl, paths, cls, coverage, idx, meta, err, cov = common.prepare(split, "full")
    reader = common.capture.reader()
    fiber = Fiber(reader)
    memory = NounMatch(data.ROOT / "baselines/text601_k8_sum", common.capture.reference()[0])
    a, _ = routes.tables(fiber, memory, q, memory.draw, "source", "exchange")
    b, _ = routes.tables(fiber, memory, g, memory.photo, "target", "exchange")
    p, replay = study.pool(q, paths["sketch"], reader, fiber, memory)
    text = data.base.historical()(memory.b1, q["u"], 601, 30.)
    groups = [torch.where(gl == c)[0] for c in range(len(cls))]
    rng = torch.Generator().manual_seed(42)
    perms = []
    for _ in range(16):
        perm = torch.empty_like(gl)
        for group in groups:
            perm[group] = group[torch.randperm(len(group), generator=rng)]
        assert torch.equal(perm.sort().values, torch.arange(len(gl))) and torch.equal(gl, gl[perm])
        perms.append(perm.cuda())
    groups = [v.cuda() for v in groups]
    gl = gl.cuda()
    count = defaultdict(list)
    k = 200 if split == "sketchy_2" else 100
    for i in range(0, len(ql), 128):
        sl = slice(i, i + 128)
        _, vis, _, like = common.similarities(q, g, cov, sl)
        geom = ((a["t"][sl] @ b["h"].T + vis) / 2) * like
        scores = {"plain": (text[sl] @ g["u"].T, q["p"][sl] @ g["p"].T),
                  "local": (geom, p[full.PRIMARY][sl] @ b["lex"].T)}
        for key, (visual, word) in scores.items():
            assert word.min() >= 0 and torch.isfinite(word).all()
            rows, sampled = contrast(visual, word, ql[sl].cuda(), groups, gl, k, perms)
            count[key].append(rows)
            count[key + "_sampled"].append(sampled)
        if i % 2048 == 0:
            print(split, i, flush=True)
    fields = {name: np.concatenate(v) for name, v in count.items()}
    output = data.OUT / f"coupling-{split}.npz"
    np.savez_compressed(output, **fields, query_index=idx, class_id=ql.numpy())
    report = {}
    for key in scores:
        actual, mean, variance, lower, best = fields[key].T
        trials = fields[key + "_sampled"]
        failed = actual >= k
        report[key] = dict(failed=int(failed.sum()), zero_after=float((trials >= k).sum(0).mean()),
                           guaranteed_95=int((lower[failed] >= .95).sum()),
                           mean_bound=float(lower[failed].mean()),
                           recovered=float((trials[failed] < k).sum(0).mean()),
                           introduced=float((trials[~failed] >= k).sum(0).mean()),
                           mean_outrank=[float(x.mean()) for x in (actual, mean, trials)])
    data.encode.write_json(output.with_suffix(".json"), dict(split=split, seed=42, classes=cls, coverage=coverage,
        k=k, bank=meta["bank_sha256"], sources=sources(), npz_sha256=data.encode.sha(output), replay=replay,
        columns=["observed", "expectation", "variance", "lower_bound_hit", "best_positive"],
        description="Label-assisted diagnostic only. Only errors above the unchanged best positive are counted.",
        results=report))
    print(split, report, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=data.SPLITS)
    run(p.parse_args().split)
