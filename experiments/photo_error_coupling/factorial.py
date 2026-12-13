"""Separately break positive and negative photo alignment, then intervene symmetrically."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from experiments.layernorm_fiber import common, routes
from experiments.local_lexical_agreement import full, study
from experiments.photo_error_coupling import study as reference
from tf_sbir.layernorm_fiber import Fiber
from tf_sbir.single_noun import NounMatch


data = common.data


def crossed(geometry, word, target, permutations):
    real = geometry.double() * word.double()
    maximum = real.masked_fill(~target, -torch.inf).max(1).values
    original = ((real > maximum[:, None]) & ~target).sum(1)
    outcomes = []
    for perm in permutations:
        other = geometry.double() * word[:, perm].double()
        changed = other.masked_fill(~target, -torch.inf).max(1).values
        def errors(row, threshold):
            return ((row > threshold[:, None]) & ~target).sum(1)
        outcomes.append(torch.stack([original, errors(other, maximum), errors(real, changed), errors(other, changed)], 1))
    return torch.stack(outcomes, 1).int().cpu().numpy()


@torch.inference_mode()
def run(split):
    data.setup()
    old = data.OUT / f"coupling-{split}.json"
    earlier = data.evaluate.read(old)
    assert earlier["sources"] == reference.sources()
    assert earlier["npz_sha256"] == data.encode.sha(old.with_suffix(".npz"))
    q, g, ql, gl, paths, cls, coverage, idx, meta, err, cov = common.prepare(split, "full")
    reader = common.capture.reader()
    fiber = Fiber(reader)
    memory = NounMatch(data.ROOT / "baselines/text601_k8_sum", common.capture.reference()[0])
    a, _ = routes.tables(fiber, memory, q, memory.draw, "source", "exchange")
    b, _ = routes.tables(fiber, memory, g, memory.photo, "target", "exchange")
    probs, replay = study.pool(q, paths["sketch"], reader, fiber, memory)
    text = data.base.historical()(memory.b1, q["u"], 601, 30.)
    groups = [torch.where(gl == c)[0] for c in range(len(cls))]
    rng = torch.Generator().manual_seed(42)
    permutations = []
    for _ in range(16):
        order = torch.empty_like(gl)
        for group in groups:
            order[group] = group[torch.randperm(len(group), generator=rng)]
        assert torch.equal(order.sort().values, torch.arange(len(gl))) and torch.equal(gl, gl[order])
        permutations.append(order.cuda())
    hist = defaultdict(list)
    for i in range(0, len(ql), 128):
        sl = slice(i, i + 128)
        _, vis, _, like = common.similarities(q, g, cov, sl)
        geom = ((a["t"][sl] @ b["h"].T + vis) / 2) * like
        mats = {"plain": (text[sl] @ g["u"].T, q["p"][sl] @ g["p"].T),
                "local": (geom, probs[full.PRIMARY][sl] @ b["lex"].T)}
        target = (ql[sl, None] == gl[None]).cuda()
        for key, (geom, word) in mats.items():
            hist[key].append(crossed(geom, word, target, permutations))
        if i % 4096 == 0:
            print(split, i, flush=True)
    k = earlier["k"]
    arrays = {key: np.concatenate(v) for key, v in hist.items()}
    summary = {}
    with np.load(old.with_suffix(".npz")) as prior:
        for key, mat in arrays.items():
            np.testing.assert_array_equal(mat[:, 0, 0], prior[key][:, 0])
            np.testing.assert_array_equal(mat[:, :, 1], prior[key + "_sampled"])
            summary[key] = dict(misses=(mat >= k).sum(0).mean(0).tolist(),
                                mean_errors=mat.mean((0, 1)).tolist())
    f = data.OUT / f"factorial-{split}.npz"
    np.savez_compressed(f, **arrays, query_index=idx, class_id=ql.numpy())
    data.encode.write_json(f.with_suffix(".json"), dict(split=split, coverage=coverage, bank=meta["bank_sha256"],
        seed=42, k=k, replay=replay, classes=cls, sources={**reference.sources(), **common.sources(Path(__file__))},
        reference=data.encode.sha(old), npz_sha256=data.encode.sha(f), results=summary,
        arms=["unchanged", "negative", "positive", "both"], label_diagnostic=True))
    print(split, summary, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=data.SPLITS)
    run(p.parse_args().split)
