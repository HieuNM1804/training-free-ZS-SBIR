"""Contrast the three components against locked rankings and disjoint source means."""

import json
import sys
from pathlib import Path

import numpy as np
import torch

from experiments.ext1_visual_error_audit import audit, disjoint
from experiments.ext1_visual_error_audit import capture as io
from experiments.ext1_visual_error_audit import readout_parts as readout
from experiments.ext1_visual_error_audit.mvp import freeze


def grouped(qh, gh, gl, src):
    fold = disjoint.partition(src.numpy(), gl.numpy())
    side = torch.tensor(fold)
    loc = 25 * side + gl
    # Every gallery row contributes once. Repeated drawings share their source's weight.
    gw = torch.zeros(75, len(gl), dtype=torch.double)
    gw[loc, torch.arange(len(gl))] = 1
    qw = torch.zeros(50, len(src), dtype=torch.double)
    qw[loc[src], torch.arange(len(src))] = 1 / src.bincount()[src].double()
    torch.testing.assert_close(qw.sum(1), gw[:50].sum(1), rtol=0, atol=1e-9)
    assert (gw[:50].sum(1) == 50).all() and gw.sum(0).min() == 1
    gw, qw = gw.cuda(), qw.cuda()
    gw /= gw.sum(1, keepdim=True)
    qw /= qw.sum(1, keepdim=True)
    # 5 groups x 25 classes x 3 components in a common 512-dimensional space.
    mean = torch.cat([qw @ qh.flatten(1), gw @ gh.flatten(1)]).view(-1, 512)
    gram = (mean @ mean.T).view(5, 25, 3, 5, 25, 3)
    return gram.cpu().numpy(), fold


@torch.inference_mode()
def run(commit):
    io.setup()
    q, qh, mq = readout.read("sketch", commit)
    g, gh, mg = readout.read("photo", commit)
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
        v = (contrasts.double().flatten(0, 1) @ gh.flatten(1)).view(len(ix), 4, 3, 512)
        mat = qh[ix, None] @ v.transpose(2, 3)
        full = (contrasts * sim[:, None]).sum(2)
        torch.testing.assert_close(mat.sum((2, 3)), full.double(), atol=4e-6, rtol=0)
        table.append(mat.cpu())
        totals.append(full.cpu())
        costs.append(neg.sum(1).cpu())
        if lo % 4096 == 0:
            print(lo, flush=True)
    gram, fold = grouped(qh, gh, gl, src)
    f = io.OUT / "readout-parts.npz"
    np.savez_compressed(
        f,
        gram=gram,
        fold=fold,
        matrix=torch.cat(table).numpy(),
        total=torch.cat(totals).numpy(),
        loss=torch.cat(costs).numpy(),
        source_id=src.numpy(),
        class_id=labels.numpy(),
        photo_class=gl.numpy(),
    )
    files = [
        __file__,
        io.__file__,
        audit.__file__,
        readout.__file__,
        disjoint.__file__,
        freeze.__file__,
        readout.PLAN,
        io.fixed.__file__,
    ]
    m = dict(
        base_commit=commit,
        branch=readout.BRANCH,
        split="sketchy_1",
        seed=42,
        seen=0,
        sha256=io.sha(f),
        inputs=[mq, mg],
        checkpoint=io.visual.CHECKPOINT_SHA,
        gpu=torch.cuda.get_device_name(),
        coverage=io.COVERAGE,
        terms=readout.TERMS,
        contrasts=["wrong", "category", "source", "inversions"],
        sources={Path(k).relative_to(io.ROOT).as_posix(): io.sha(k) for k in files},
    )
    f.with_suffix(".json").write_text(json.dumps(m, indent=2))
    print("ready", f.stat().st_size, flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
