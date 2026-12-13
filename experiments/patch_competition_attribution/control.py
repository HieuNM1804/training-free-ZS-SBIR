"""Sign reversal as an isometric null for the apparent AP interaction of two log factors."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from experiments.layernorm_fiber import common, routes
from experiments.patch_competition_attribution import study
from tf_sbir.layernorm_fiber import Fiber
from tf_sbir.single_noun import NounMatch


data = common.data


@torch.inference_mode()
def run(split):
    data.setup()
    old = data.OUT / f"competition-{split}.json"
    record = data.evaluate.read(old)
    assert record["sources"] == study.sources() and data.encode.sha(old.with_suffix(".npz")) == record["npz_sha256"]
    q, g, ql, gl, paths, cls, coverage, idx, meta, err, cov = common.prepare(split, "full")
    reader = common.capture.reader()
    fiber = Fiber(reader)
    memory = NounMatch(data.ROOT / "baselines/text601_k8_sum", common.capture.reference()[0])
    a, _ = routes.tables(fiber, memory, q, memory.draw, "source", "exchange")
    b, _ = routes.tables(fiber, memory, g, memory.photo, "target", "exchange")
    fields, checks = study.spatial(paths["sketch"], reader, memory.draw)
    base = a["updated"]
    logp = base.clamp_min(1e-35).log()
    variants = ("intrinsic", "dependence", "observed")
    vectors = torch.stack([fields[k] for k in variants], dim=1).double()
    mu = (vectors * base.double()[:, None, :]).sum(2, keepdim=True)
    centered = vectors - mu
    gram = (centered * base.double()[:, None, :]) @ centered.transpose(1, 2)
    assert (centered[:, 0] + centered[:, 1] - centered[:, 2]).abs().max() < 2e-6
    # P0 +/- under log-ratio coordinates differs only by a sign. This fixes
    # the whole centered Gram matrix, including covariance under the original P0.
    reverse = {k: (logp - fields[k]).softmax(1) for k in variants}
    hist = defaultdict(list)
    with np.load(old.with_suffix(".npz")) as baseline:
        np.testing.assert_array_equal(idx, baseline["query_index"])
        np.testing.assert_array_equal(ql.numpy(), baseline["class_id"])
        for key in ("control", *variants):
            hist[key].append(torch.from_numpy(baseline[key]))
    for i in range(0, len(ql), 64):
        sl = slice(i, i + 64)
        _, vis, _, like = common.similarities(q, g, cov, sl)
        geom = ((a["t"][sl] @ b["h"].T + vis) / 2) * like
        for key, p in reverse.items():
            score = (p[sl] @ b["lex"].T) * geom
            hist["negative/" + key].append(data.metric(score, ql[sl], gl, split, canonical=i % 4096 == 0))
        if i % 4096 == 0:
            print(split, i, flush=True)
    data.save("symmetric", split, hist, ql, gl, idx, cls, coverage, meta,
              {**study.sources(), **common.sources(Path(__file__))},
              dict(phase="full", b1_replay=err, checks=checks, order=variants, reference=data.encode.sha(old)),
              dict(gram=gram.float().cpu().numpy()))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=data.SPLITS)
    run(p.parse_args().split)
