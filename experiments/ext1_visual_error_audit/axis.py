"""Attribution of a fixed cosine margin and the AP-weighted error to coordinate amplitudes."""

import json
import sys
from pathlib import Path

import numpy as np
import torch

from experiments.ext1_visual_error_audit import audit, coordinates, direction_pairs
from experiments.ext1_visual_error_audit import capture as io
from experiments.ext1_visual_error_audit.mvp import freeze

BRANCH = "research/axis-burden-audit"
PLAN = io.ROOT / "docs/results/ext1-visual-error-audit/axis-protocol.md"


def percent(v):
    x = v.contiguous()
    sorted_x = x.sort(1).values
    a = torch.searchsorted(sorted_x, x)
    b = torch.searchsorted(sorted_x, x, right=True)
    out = (a + b).double() / (2 * x.shape[1])
    assert out.mean(1).sub(0.5).abs().max() < 1e-10
    return out


def arrays(q, g, op, u):
    q = q.double() @ u
    g = g.double() @ u
    w = percent((op @ u).norm(dim=0)[None, :])
    return q, g, q * percent(q.abs()), g * percent(g.abs()), q * w


def measures(values, sl, weight, check):
    q, g, query, gallery, fixed = values
    part = weight @ g
    p = weight @ gallery
    result = torch.column_stack(
        [
            (q[sl] * part).sum(1),
            (query[sl] * part).sum(1),
            (q[sl] * p).sum(1),
            (fixed[sl] * part).sum(1),
        ]
    )
    if check:
        i = sl.start
        pair = q[i, None, :] * g
        local = [
            pair.sum(1),
            (query[i, None, :] * g).sum(1),
            (q[i, None, :] * gallery).sum(1),
            (fixed[i, None, :] * g).sum(1),
        ]
        direct = weight[:1] @ torch.stack(local, 1)
        torch.testing.assert_close(result[:1], direct, atol=1e-10, rtol=1e-9)
    return result


@torch.inference_mode()
def run(role, commit):
    io.setup()
    u, code = coordinates.basis(role)
    _, sketch, op, cache = freeze.cached("sketch")
    photo, meta = freeze.source("photo")
    op = {k: t.double() for k, t in op.items()}
    proj = freeze.linear(torch.eye(768, device="cuda", dtype=torch.double), op)
    q, g = sketch["visual"].cuda(), photo["visual"].cuda()
    native = arrays(q, g, proj, torch.eye(512, device="cuda", dtype=torch.double))
    control = arrays(q, g, proj, u)
    _, gl, src = io.labels()
    cls = gl[src]
    records = []
    checks = []
    for lo in range(0, len(q), 64):
        sl = slice(lo, lo + 64)
        s = q[sl] @ g.T
        same = cls[sl, None].cuda() == gl[None, :].cuda()
        w, cost = direction_pairs.inverted(s, same)
        pos = same.double() / same.sum(1, keepdim=True)
        neg = (~same).double() / (~same).sum(1, keepdim=True)
        values = []
        for weight in (pos - neg, -w):
            lhs = measures(native, sl, weight, lo % 4096 == 0)
            rhs = measures(control, sl, weight, lo % 4096 == 0)
            torch.testing.assert_close(lhs[:, 0], rhs[:, 0], atol=1e-10, rtol=1e-9)
            torch.testing.assert_close(
                lhs[:, 0], (s.double() * weight).sum(1), atol=3e-6, rtol=1e-5
            )
            values.append(torch.stack([lhs, rhs], dim=1))
        records.append(torch.stack(values, dim=1).cpu())
        checks.append(cost.cpu())
        if lo % 4096 == 0:
            print(role, lo, flush=True)
    values = torch.cat(records)
    f = io.OUT / ("axis-" + role + ".npz")
    np.savez_compressed(
        f,
        values=values.numpy(),
        cost=torch.cat(checks).numpy(),
        class_id=cls.numpy(),
        photo_class=gl.numpy(),
        source_id=src.numpy(),
        query_index=np.arange(len(src)),
    )
    files = [
        __file__,
        PLAN,
        coordinates.__file__,
        direction_pairs.__file__,
        audit.__file__,
        io.__file__,
        freeze.__file__,
        io.fixed.__file__,
    ]
    info = {
        "branch": BRANCH,
        "base_commit": commit,
        "seen": 0,
        "split": "sketchy_1",
        "seed": 42,
        "role": role,
        "gpu": torch.cuda.get_device_name(),
        "coverage": io.COVERAGE,
        "inputs": meta["tensors"],
        "cache": cache,
        "columns": ["total", "query", "gallery", "projection"],
        "metric": ["margin", "harm"],
        "checkpoint": io.visual.CHECKPOINT_SHA,
        "sources": {Path(p).relative_to(io.ROOT).as_posix(): io.sha(p) for p in files},
        "basis_sha": code,
        "sha256": io.sha(f),
    }
    f.with_suffix(".json").write_text(json.dumps(info, indent=2))
    print("ready", role, f.stat().st_size, flush=True)


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2])
