"""The projection residual as a sum over unordered spatial pairs, without re-ranking."""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.ext1_visual_error_audit import audit, direction
from experiments.ext1_visual_error_audit import capture as io
from experiments.ext1_visual_error_audit import support as first
from experiments.ext1_visual_error_audit.mvp import bilinear, freeze

PLAN = io.ROOT / "docs/results/ext1-visual-error-audit/direction-pairs-protocol.md"
GROUPS = ["all", "ink", "mixed", "flat", "local", "far"]


def matched(s, same):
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
    return w, n.double()


def inverted(s, same):
    rank = audit.order(s).to("cuda", dtype=torch.long)
    order = rank.argsort(1)
    hit = same.gather(1, order)
    p = hit.sum(1, keepdim=True)
    r = torch.arange(1, s.shape[1] + 1, device="cuda", dtype=torch.double)
    cost = hit / (p * r)
    pos = cost * (r - hit.cumsum(1))
    neg = (~hit) * cost.flip(1).cumsum(1).flip(1)
    torch.testing.assert_close(pos.sum(1), neg.sum(1), atol=1e-10, rtol=0)
    return (pos - neg).gather(1, rank - 1), pos.sum(1)


def pair_values(matrix, p, i, j):
    diag = matrix.diagonal(dim1=1, dim2=2)
    return (
        p[:, i].square() * diag[:, j]
        + p[:, j].square() * diag[:, i]
        - 2 * p[:, i] * p[:, j] * matrix[:, i, j]
    )


def decompose(m, u, g, edge, w, check):
    c = (m.flatten(0, 1) @ g.T).view(len(m), 49, len(g)).double()
    m = m.double()
    p = F.normalize((m @ u.double()[:, :, None]).squeeze(2), dim=1)
    d = (c * w[:, None, :]) @ c.transpose(1, 2)
    gram = m @ m.transpose(1, 2)
    i, j = torch.triu_indices(49, 49, offset=1, device="cuda")
    assert len(i) == 1176
    diff = pair_values(d, p, i, j)
    length = pair_values(gram, p, i, j)
    assert length.min() >= -1e-10
    if check:
        v = p[0, i, None] * m[0, j] - p[0, j, None] * m[0, i]
        torch.testing.assert_close(length[0], v.square().sum(1), atol=1e-10, rtol=1e-9)
        absval = p[0, i[:16], None] * c[0, j[:16]] - p[0, j[:16], None] * c[0, i[:16]]
        torch.testing.assert_close(
            diff[0, :16], absval.square() @ w[0], rtol=1e-8, atol=1e-10
        )
    remainder = c.square().sum(1) - (p[:, None, :] @ c).squeeze(1).square()
    torch.testing.assert_close(
        diff.sum(1), (remainder * w).sum(1), atol=1e-9, rtol=1e-7
    )
    count = edge[:, i].long() + edge[:, j].long()
    adjacent = (((i // 7 - j // 7).abs() + (i % 7 - j % 7).abs()) == 1).expand_as(count)
    masks = torch.stack(
        [count >= 0, count == 2, count == 1, count == 0, adjacent, ~adjacent], dim=1
    ).double()
    return masks @ torch.stack([length, diff], dim=2)


@torch.inference_mode()
def run(role, commit):
    io.setup()
    assert role in ("matched", "inverted")
    m, u, cache = bilinear.messages("sketch")
    edge = freeze.source("sketch")[0]["edge"].cuda() > 0
    photo, meta = freeze.source("photo")
    g = photo["visual"].cuda()
    _, gl, src = io.labels()
    cls = gl[src]
    output, counts = [], []
    for lo in range(0, len(u), 64):
        sl = slice(lo, lo + 64)
        s = u[sl] @ g.T
        same = cls[sl, None].cuda() == gl[None, :].cuda()
        w, n = (matched if role == "matched" else inverted)(s, same)
        output.append(decompose(m[sl], u[sl], g, edge[sl], w, lo % 2048 == 0).cpu())
        counts.append(n.cpu())
        if lo % 4096 == 0:
            print(role, lo, flush=True)
    path = io.OUT / ("direction-pairs-" + role + ".npz")
    np.savez_compressed(
        path,
        value=torch.cat(output).numpy(),
        control=torch.cat(counts).numpy(),
        class_id=cls.numpy(),
        photo_class=gl.numpy(),
        source_id=src.numpy(),
    )
    files = [
        __file__,
        PLAN,
        io.__file__,
        freeze.__file__,
        bilinear.__file__,
        audit.__file__,
        first.__file__,
        direction.__file__,
        io.fixed.__file__,
    ]
    record = {
        "branch": direction.BRANCH,
        "base_commit": commit,
        "seen": 0,
        "split": "sketchy_1",
        "seed": 42,
        "role": role,
        "gpu": torch.cuda.get_device_name(),
        "coverage": io.COVERAGE,
        "inputs": meta["tensors"],
        "cache": cache,
        "groups": GROUPS,
        "columns": ["trace", "contrast"],
        "checkpoint": io.visual.CHECKPOINT_SHA,
        "sources": {Path(f).relative_to(io.ROOT).as_posix(): io.sha(f) for f in files},
        "sha256": io.sha(path),
    }
    path.with_suffix(".json").write_text(json.dumps(record, indent=2))
    print("ready", role, path.stat().st_size, flush=True)


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2])
