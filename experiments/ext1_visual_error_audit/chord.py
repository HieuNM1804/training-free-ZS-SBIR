"""Exact radial cancellation on sketch-source pairs. Diagnostic on the original ranking."""

import json
import sys
from pathlib import Path

import numpy as np
import torch

from experiments.ext1_visual_error_audit import audit, origins
from experiments.ext1_visual_error_audit import capture as io
from experiments.ext1_visual_error_audit import readout_parts as readout
from experiments.ext1_visual_error_audit.mvp import freeze

PLAN = io.ROOT / "docs/results/ext1-visual-error-audit/chord-protocol.md"
NAMES = [
    "rgb",
    "within",
    "position",
    "constant",
    "attention",
    "mlp",
    "beta",
    "shared",
    "specific",
]


def components(role, commit):
    native, x, m = origins.read(role, commit)
    _, parts, _ = readout.read(role, commit)
    assert x.shape[1] == 27 and origins.NAMES[4:26:2] == [
        "attention" + str(i) for i in range(1, 12)
    ]
    steps = torch.stack(
        [
            x[:, 4:26:2].sum(1, dtype=torch.double),
            x[:, 5:26:2].sum(1, dtype=torch.double),
        ],
        1,
    )
    group = torch.cat((x[:, :4].double(), steps, x[:, -1:].double(), parts[:, 1:]), 1)
    torch.testing.assert_close(group.sum(1), native.double(), atol=2e-6, rtol=0)
    return native, group, m


@torch.inference_mode()
def run(commit):
    io.setup()
    q, qh, mq = components("sketch", commit)
    g, gh, mg = components("photo", commit)
    _, gl, src = io.labels()
    labels = gl[src]
    c = gl.bincount()[labels].cuda().float()[:, None]
    all_g, sr, cl = gl.cuda(), src.cuda(), labels.cuda()
    h = torch.arange(1, len(g) + 1, device="cuda", dtype=torch.double)
    costs, totals, table = [], [], []
    for lo in range(0, len(q), 64):
        ix = torch.arange(lo, min(lo + 64, len(q)), device="cuda")
        sim = q[ix] @ g.T
        rank = audit.order(sim).cuda().long()
        order = rank.argsort(1)
        hit = all_g[None, :] == cl[ix, None]
        hits = hit.gather(1, order)
        cost = (hits / h) / c[ix]
        neg = (~hits) * cost.flip(1).cumsum(1).flip(1)
        pos = cost * (~hits).cumsum(1)
        torch.testing.assert_close(neg.sum(1), pos.sum(1), atol=1e-9, rtol=0)
        inv = (neg - pos).gather(1, rank - 1).float()
        miss = (~hit).float() / (len(g) - c[ix])
        target = torch.zeros_like(sim).scatter_(1, sr[ix, None], 1.0)
        same = (hit.float() - target) / (c[ix] - 1)
        contrasts = torch.stack((miss, same - miss, target - same, inv), 1)
        basis = (contrasts.double().flatten(0, 1) @ g.double()).view(len(ix), 4, 512)
        summ = q[ix].double() + g[sr[ix]].double()
        assert summ.norm(dim=1).min() > 1e-6
        middle = torch.nn.functional.normalize(summ, dim=1)
        diff = qh[ix] - gh[sr[ix]]
        radial = (diff * middle[:, None]).sum(2, keepdim=True) * middle[:, None]
        tangent = diff - radial
        torch.testing.assert_close(
            radial.sum(1), torch.zeros_like(middle), atol=3e-6, rtol=0
        )
        exact = torch.stack((q[ix], g[sr[ix]]), 1).double() @ basis.transpose(1, 2)
        direct = diff @ basis.transpose(1, 2)
        side = tangent @ basis.transpose(1, 2)
        for v in (direct, side):
            torch.testing.assert_close(
                v.sum(1), exact[:, 0] - exact[:, 1], atol=4e-6, rtol=0
            )
        table.append(torch.stack([direct, side], 1).cpu())
        costs.append(neg.sum(1).cpu())
        totals.append(exact.cpu())
        if lo % 4096 == 0:
            print(lo, flush=True)
    f = io.OUT / "chord.npz"
    np.savez_compressed(
        f,
        source_id=src.numpy(),
        class_id=labels.numpy(),
        photo_class=gl.numpy(),
        loss=torch.cat(costs).numpy(),
        totals=torch.cat(totals).numpy(),
        effects=torch.cat(table).numpy(),
    )
    files = [
        __file__,
        io.__file__,
        audit.__file__,
        origins.__file__,
        readout.__file__,
        freeze.__file__,
        PLAN,
        origins.PLAN,
    ]
    meta = {
        "base_commit": commit,
        "branch": origins.BRANCH,
        "split": "sketchy_1",
        "seed": 42,
        "seen": 0,
        "sha256": io.sha(f),
        "inputs": [mq, mg],
        "checkpoint": io.visual.CHECKPOINT_SHA,
        "gpu": torch.cuda.get_device_name(),
        "coverage": io.COVERAGE,
        "terms": NAMES,
        "variants": ["raw", "tangent"],
        "contrasts": ["wrong", "category", "source", "inversions"],
        "sources": {Path(k).relative_to(io.ROOT).as_posix(): io.sha(k) for k in files},
    }
    f.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    print("ready", f.stat().st_size, flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
