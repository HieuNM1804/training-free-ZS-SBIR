"""Analytic null response for one frozen photo. Labels are only attached after computing the feature."""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.ext1_visual_error_audit import capture as io
from experiments.ext1_visual_error_audit.mvp import freeze

PLAN = io.ROOT / "docs/results/ext1-visual-error-audit/response-protocol.md"
BRANCH = "research/frozen-photo-response"


def measure(g, b, form):
    if form == "linear":
        r = (g @ b.T).square().sum(1)
        d = g.square() @ b.square().sum(0)
    else:
        gram = b.T @ b
        r = ((g @ gram) * g).sum(1)
        d = (g.square() * gram.diagonal()).sum(1)
    return torch.column_stack([r, d])


@torch.inference_mode()
def run(form, commit):
    io.setup()
    assert form in ("linear", "gram")
    values, old, op, cache = freeze.cached("photo")
    info = freeze.source("photo")[1]
    op = {k: x.double() for k, x in op.items()}
    b = freeze.linear(torch.eye(768, device="cuda", dtype=torch.double), op)
    g = old["visual"].cuda().double()
    r = measure(g, b, form)
    torch.testing.assert_close(measure(g[:1], b, form), r[:1], rtol=1e-10, atol=1e-10)
    assert r.min() > 0 and torch.isfinite(r).all()
    lengths = []
    for i in range(0, len(g), 128):
        sl = slice(i, i + 128)
        v = values[sl].cuda().double()
        a = old["attention"][sl].cuda().double()
        z = freeze.pool(v, a, op)
        torch.testing.assert_close(F.normalize(z, dim=1), g[sl], rtol=0, atol=1e-6)
        lengths.append(z.norm(dim=1))
    statistic = torch.column_stack(
        [r, torch.cat(lengths), old["edge"].cuda().double().sum(1)]
    )
    _, gl, src = io.labels()
    f = io.OUT / ("response-" + form + ".npz")
    np.savez_compressed(
        f,
        stats=statistic.cpu().numpy(),
        photo_class=gl.numpy(),
        source_id=src.numpy(),
        class_id=gl[src].numpy(),
        query_index=np.arange(len(src)),
    )
    sources = [__file__, PLAN, io.__file__, io.fixed.__file__, freeze.__file__]
    record = {
        "branch": BRANCH,
        "base_commit": commit,
        "seed": 42,
        "split": "sketchy_1",
        "seen": 0,
        "role": form,
        "columns": ["full", "diagonal", "length", "edge"],
        "coverage": io.COVERAGE,
        "gpu": torch.cuda.get_device_name(),
        "inputs": info["tensors"],
        "cache": cache,
        "checkpoint": io.visual.CHECKPOINT_SHA,
        "sha256": io.sha(f),
        "sources": {
            Path(x).relative_to(io.ROOT).as_posix(): io.sha(x) for x in sources
        },
    }
    f.with_suffix(".json").write_text(json.dumps(record, indent=2))
    print("ready", form, f.stat().st_size, flush=True)


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2])
