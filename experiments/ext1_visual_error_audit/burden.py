"""Attribution to positive and negative gallery rows without changing a single retrieval rank."""

import json
import sys
from pathlib import Path

import numpy as np
import torch

from experiments.ext1_visual_error_audit import audit, disjoint
from experiments.ext1_visual_error_audit import capture as io
from experiments.ext1_visual_error_audit.mvp import freeze

PLAN = io.ROOT / "docs/results/ext1-visual-error-audit/burden-protocol.md"
BRANCH = "research/paired-photo-burden"


def count():
    sketch, sm = freeze.source("sketch")
    photo, pm = freeze.source("photo")
    x, y = sketch["visual"].cuda(), photo["visual"].cuda()
    _, gl, src = io.labels()
    cls = gl[src]
    fold = disjoint.partition(src.numpy(), gl.numpy())
    split = torch.tensor(fold)[src]
    scale = src.bincount()[src].double().reciprocal() / 50
    group = cls + 25 * split
    assert torch.allclose(
        torch.zeros(50, dtype=torch.double).index_add_(0, group, scale),
        torch.ones(50, dtype=torch.double),
    )
    tally = torch.zeros(50, len(gl), 2, device="cuda", dtype=torch.double)
    r = torch.arange(1, len(gl) + 1, device="cuda", dtype=torch.double)
    totals = []
    for lo in range(0, len(cls), 64):
        sl = slice(lo, lo + 64)
        sim = x[sl] @ y.T
        rank = audit.order(sim).to("cuda", dtype=torch.long)
        order = rank.argsort(1)
        hit = gl.cuda()[order] == cls[sl, None].cuda()
        p = hit.sum(1, keepdim=True)
        n = len(gl) - p
        positive = hit.cumsum(1)
        ahead = r - positive
        cost = hit / (p * r)
        pos = cost * ahead
        neg = (~hit) * cost.flip(1).cumsum(1).flip(1)
        torch.testing.assert_close(pos.sum(1), neg.sum(1), rtol=0, atol=1e-10)
        invpos = hit * ahead
        invneg = (~hit) * (p - positive)
        torch.testing.assert_close(
            invpos.sum(1), invneg.double().sum(1), rtol=0, atol=1e-9
        )
        inv = (invpos + invneg) / (p * n)
        values = torch.stack(
            [(pos + neg).gather(1, rank - 1), inv.gather(1, rank - 1)], 2
        )
        weights = torch.zeros(50, len(values), device="cuda", dtype=torch.double)
        weights[group[sl].cuda(), torch.arange(len(values), device="cuda")] = scale[
            sl
        ].cuda()
        tally.add_((weights @ values.flatten(1)).view_as(tally))
        totals.append(
            torch.stack((pos.sum(1), invpos.sum(1) / (p * n).squeeze(1)), 1).cpu()
        )
        if lo % 4096 == 0:
            print(lo, flush=True)
    assert sm["tensors"] == pm["tensors"]
    return {
        "class_id": cls.numpy(),
        "photo_class": gl.numpy(),
        "source_id": src.numpy(),
        "fold": fold,
        "sums": tally.view(2, 25, len(gl), 2).float().cpu().numpy(),
        "totals": torch.cat(totals).numpy(),
    }, sm["tensors"]


def quality():
    values, ref, op, meta = freeze.cached("photo")
    op = {k: t.double() for k, t in op.items()}
    output = freeze.linear(
        torch.eye(768, device="cuda", dtype=torch.double), op
    ).reshape(12, 64, 512)
    gram = output @ output.transpose(1, 2)
    rows = []
    for lo in range(0, len(values), 128):
        sl = slice(lo, lo + 128)
        v = values[sl].cuda().double()
        a = ref["attention"][sl].cuda().double()
        z = freeze.pool(v, a, op)
        length = z.norm(dim=-1)
        torch.testing.assert_close(
            z / length[:, None], ref["visual"][sl].cuda().double(), atol=1e-6, rtol=0
        )
        norm = ((v @ gram) * v).sum(-1)
        second = (a * norm).sum((1, 2)) * 12
        agree = length / second.sqrt()
        assert 0 < agree.min() and agree.max() <= 1 + 1e-6
        if lo == 0:
            single = torch.einsum("hic,hcd->hid", v[0], output)
            torch.testing.assert_close(
                single.square().sum(2), norm[0], rtol=1e-9, atol=1e-11
            )
            torch.testing.assert_close(
                (a[0, :, :, None] * single).sum((0, 1)), z[0], rtol=1e-9, atol=1e-11
            )
        rows.append(torch.column_stack([length, agree, second]).cpu())
    return {"quality": torch.cat(rows).numpy()}, meta


@torch.inference_mode()
def run(role, commit):
    io.setup()
    assert role in ("cost", "quality")
    arrays, inputs = count() if role == "cost" else quality()
    f = io.OUT / ("burden-" + role + ".npz")
    np.savez_compressed(f, **arrays)
    sources = [
        __file__,
        PLAN,
        io.__file__,
        disjoint.__file__,
        freeze.__file__,
        audit.__file__,
        io.fixed.__file__,
    ]
    m = {
        "branch": BRANCH,
        "base_commit": commit,
        "seed": 42,
        "seen": 0,
        "role": role,
        "split": "sketchy_1",
        "sha256": io.sha(f),
        "inputs": inputs,
        "gpu": torch.cuda.get_device_name(),
        "coverage": io.COVERAGE,
        "checkpoint": io.visual.CHECKPOINT_SHA,
        "columns": ["loss", "inversions"]
        if role == "cost"
        else ["norm", "agreement", "second"],
        "sources": {
            Path(p).relative_to(io.ROOT).as_posix(): io.sha(p) for p in sources
        },
    }
    f.with_suffix(".json").write_text(json.dumps(m, indent=2))
    print("ready", role, f.stat().st_size, flush=True)


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2])
