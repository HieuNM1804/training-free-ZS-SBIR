"""Contribution to the fixed AP-weighted inversions and disjoint-source direction only."""

import json
import sys
from pathlib import Path

import numpy as np
import torch

from experiments.ext1_visual_error_audit import audit, disjoint, origins
from experiments.ext1_visual_error_audit import capture as io
from experiments.ext1_visual_error_audit import readout_parts as readout
from experiments.ext1_visual_error_audit.mvp import freeze


def grouped(qh, gh, g, gl, src):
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

    def avg(w, x):
        return torch.cat(
            [w @ p.to(torch.double).flatten(1) for p in x.split(1, 1)], dim=1
        )

    a = avg(qw, qh)
    b = avg(gw[:50], gh)
    extra = gw[50:] @ g.double()
    stacked = torch.cat((a, b)).view(-1, 512)
    cross = (stacked @ extra.T).view(4, 25, len(origins.NAMES), 25)
    return cross.cpu().numpy(), fold


@torch.inference_mode()
def run(commit):
    io.setup()
    q, qh, mq = origins.read("sketch", commit)
    g, gh, mg = origins.read("photo", commit)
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
        v = (contrasts.double().flatten(0, 1) @ g.double()).view(len(ix), 4, 512)
        table.append((v @ qh[ix].double().transpose(1, 2)).cpu())
        totals.append((contrasts * sim[:, None]).sum(2).cpu())
        costs.append(neg.sum(1).cpu())
        if lo % 4096 == 0:
            print(lo, flush=True)
    cross, fold = grouped(qh, gh, g, gl, src)
    matrix = torch.cat(table)
    grouped_sums = torch.zeros(25, 4, matrix.size(2), dtype=torch.double)
    grouped_sums.index_add_(0, labels, matrix)
    f = io.OUT / "origins.npz"
    np.savez_compressed(
        f,
        cross=cross,
        fold=fold,
        sums=grouped_sums.numpy(),
        total=torch.cat(totals).numpy(),
        loss=torch.cat(costs).numpy(),
        reconstruction=matrix.sum(2).numpy(),
        source_id=src.numpy(),
        class_id=labels.numpy(),
        photo_class=gl.numpy(),
    )
    files = [
        __file__,
        io.__file__,
        audit.__file__,
        origins.__file__,
        readout.__file__,
        freeze.__file__,
        disjoint.__file__,
        origins.PLAN,
        io.fixed.__file__,
        io.visual.__file__,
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
        "terms": origins.NAMES,
        "contrasts": ["wrong", "category", "source", "inversions"],
        "sources": {Path(k).relative_to(io.ROOT).as_posix(): io.sha(k) for k in files},
    }
    f.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    print("ready", f.stat().st_size, flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
