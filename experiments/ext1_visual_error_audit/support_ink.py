"""Localize the matched evidence after scoring. Never use other queries in an embedding."""

import json
import sys
from pathlib import Path

import numpy as np
import torch

from experiments.ext1_visual_error_audit import capture as io
from experiments.ext1_visual_error_audit import support as first
from experiments.ext1_visual_error_audit.mvp import freeze

PLAN = io.ROOT / "docs/results/ext1-visual-error-audit/support-ink-protocol.md"


def differences(c, s, same):
    value, order = s.sort(dim=1, stable=True)
    hit = same.gather(1, order)
    loc = torch.arange(s.shape[1], device=s.device)[None, :]
    prev = torch.where(hit, -1, loc).cummax(1).values
    succ = torch.where(hit, s.shape[1], loc).flip(1).cummin(1).values.flip(1)
    row, j = torch.where(hit & (prev >= 0) & (succ < s.shape[1]))
    left, right = prev[row, j], succ[row, j]
    below = value[row, left].double()
    above = value[row, right].double()
    point = value[row, j].double()
    ok = torch.maximum(point - below, above - point) <= first.GAPS[0]
    t = torch.where(
        above > below, (point - below) / (above - below).clamp_min(1e-30), 0.5
    )[ok]
    row = row[ok]
    n = row.bincount(minlength=len(s))
    assert n.min() > 0
    ix = torch.stack([order[row, k[ok]] for k in (j, left, right)], 1)
    mass = torch.stack([torch.ones_like(t), t - 1, -t], 1) / n[row, None]
    lookup = ix + row[:, None] * s.shape[1]
    w = (
        mass.new_zeros(s.numel())
        .index_add_(0, lookup.flatten(), mass.flatten())
        .view_as(s)
    )
    assert w.sum(1).abs().max() < 1e-9
    assert ((w * s).sum(1)).abs().max() < 1e-9
    c = c.double()
    maps = torch.stack(
        [(z @ w[..., None]).squeeze(2) for z in [c, (-c).clamp_min(0), c.square()]],
        dim=2,
    )
    assert maps[:, :, 0].sum(1).abs().max() < 2e-6
    return n, maps


@torch.inference_mode()
def run(part, commit):
    io.setup()
    assert part in ("even", "odd")
    v, old, op, meta = freeze.cached("sketch")
    opp, zm = freeze.source("photo")
    assert zm["tensors"]["sketch"] == meta["input"]
    _, gl, src = io.labels()
    cls = gl[src]
    g = gl.cuda()
    q = cls.cuda()
    y = opp["visual"].cuda()
    x = old["visual"].cuda()
    pieces = []
    op = {k: t.double() for k, t in op.items()}
    for i in range(0 if part == "even" else 64, len(x), 128):
        sl = slice(i, i + 64)
        a = old["attention"][sl].cuda().double()
        val = v[sl].cuda().double()
        local = (a[..., None] * val).transpose(1, 2).reshape(len(a), 49, 768)
        msg = freeze.linear(local, op)
        unit = msg / msg.sum(1).norm(dim=1, keepdim=True)[:, None, :]
        c = (unit.float().flatten(0, 1) @ y.T).reshape(len(a), 49, len(y))
        s = x[sl] @ y.T
        assert (c.sum(1) - s).abs().max() < 2e-6
        same = q[sl, None] == g[None, :]
        n, maps = differences(c, s, same)
        if len(pieces) == 0:
            tab = first.summarize(
                s, first.evidence(c), same, torch.arange(len(g), device="cuda"), len(g)
            )
            torch.testing.assert_close(tab[:, 0, 0], n.double())
            torch.testing.assert_close(
                tab[:, 0, 9] - tab[:, 0, 10], maps[:, :, 1].sum(1), atol=1e-7, rtol=1e-6
            )
        pieces.append((torch.arange(len(q))[sl], n.cpu(), maps.float().cpu()))
        if len(pieces) % 48 == 1:
            print(part, i, flush=True)
    ind, matched, contrast = [torch.cat(a) for a in zip(*pieces, strict=True)]
    f = io.OUT / ("support-ink-" + part + ".npz")
    np.savez_compressed(
        f,
        class_id=cls.numpy(),
        photo_class=gl.numpy(),
        source_id=src.numpy(),
        index=ind.numpy(),
        matched=matched.numpy(),
        edge=(old["edge"][ind] > 0).numpy(),
        delta=contrast.numpy(),
    )
    sources = [
        __file__,
        first.__file__,
        PLAN,
        io.__file__,
        freeze.__file__,
        io.fixed.__file__,
    ]
    manifest = {
        "split": "sketchy_1",
        "seed": 42,
        "part": part,
        "seen": 0,
        "branch": first.BRANCH,
        "base_commit": commit,
        "sha256": io.sha(f),
        "inputs": zm["tensors"],
        "cache": meta,
        "checkpoint": io.visual.CHECKPOINT_SHA,
        "gpu": torch.cuda.get_device_name(),
        "coverage": io.COVERAGE,
        "sources": {
            Path(p).relative_to(io.ROOT).as_posix(): io.sha(p) for p in sources
        },
        "border": first.GAPS[0],
        "columns": ["signed", "negative", "energy"],
    }
    f.with_suffix(".json").write_text(json.dumps(manifest, indent=2))
    print("ready", part, f.stat().st_size, int(matched.sum()), flush=True)


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2])
