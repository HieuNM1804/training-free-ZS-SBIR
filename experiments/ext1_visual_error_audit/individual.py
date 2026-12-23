"""Do individual sketches reproduce the order of AP harm on disjoint sources?"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

from experiments.ext1_visual_error_audit import capture as io
from experiments.ext1_visual_error_audit import disjoint
from experiments.ext1_visual_error_audit.mvp import freeze

PLAN = io.ROOT / "docs/results/ext1-visual-error-audit/individual-protocol.md"
BRANCH = "research/individual-order-transfer"


def mid(x):
    v = np.sort(x)
    return (v.searchsorted(x) + v.searchsorted(x, "right")) / (2 * len(x))


def pairs(g, x):
    ix = []
    for k in range(25):
        ids = np.flatnonzero(g == k)
        a, b = [np.floor(10 * mid(x[ids, j])).astype(int) for j in (2, 3)]
        group = 10 * a + b
        i, j = np.triu_indices(len(ids), 1)
        ok = group[i] == group[j]
        ix.append(np.stack([ids[i[ok]], ids[j[ok]], np.full(ok.sum(), k)]))
    out = np.concatenate(ix, 1)
    assert out.shape == (3, 62261)
    return torch.from_numpy(out).long().cuda()


def stats(pred, d):
    pred = pred.double()
    d = d.double()
    within = d - d.mean(0, keepdim=True)
    assert within.sum(0).abs().max() < 1e-10
    assert d.abs().sum() > 0 and within.abs().sum() > 0
    return torch.stack(
        [
            (pred * d).sum() / d.abs().sum(),
            (pred * d.sign()).mean(),
            (pred * within).sum() / within.abs().sum(),
        ]
    )


def auxiliary(name):
    path = io.OUT / (name + ".npz")
    m = json.loads(path.with_suffix(".json").read_bytes())
    assert io.sha(path) == m["sha256"] and m["seen"] == 0 and m["split"] == "sketchy_1"
    return np.load(path), m["sha256"]


@torch.inference_mode()
def run(role, commit):
    io.setup()
    data, base = freeze.source("sketch")
    gallery, pm = freeze.source("photo")
    assert base["tensors"] == pm["tensors"]
    _, gl, src = io.labels()
    cls = gl[src]
    fold = disjoint.partition(src.numpy(), gl.numpy())
    raw, rh = auxiliary("burden-cost")
    info, ih = auxiliary("response-linear")
    np.testing.assert_array_equal(fold, raw["fold"])
    np.testing.assert_array_equal(info["photo_class"], gl.numpy())
    np.testing.assert_array_equal(raw["source_id"], src.numpy())
    left, right, label = pairs(gl.numpy(), info["stats"])
    g = gallery["visual"].cuda()
    assert role in ("sketch", "source")
    if role == "sketch":
        x = data["visual"].cuda()
        index = src
        mass = (src.bincount()[src].double().reciprocal() / 50).cuda()
    else:
        index = src.unique()
        x = g[index.cuda()]
        mass = torch.full((len(index),), 0.02, device="cuda", dtype=torch.double)
    group = (gl[index] + 25 * torch.from_numpy(fold)[index]).cuda()
    torch.testing.assert_close(
        torch.zeros(50, device="cuda", dtype=torch.double).index_add_(0, group, mass),
        torch.ones(50, device="cuda", dtype=torch.double),
    )
    votes = torch.zeros(50, len(left), device="cuda", dtype=torch.double)
    means = torch.zeros_like(votes)
    for lo in range(0, len(x), 64):
        sl = slice(lo, lo + 64)
        cosine = x[sl] @ g.T
        dy = cosine[:, left].double() - cosine[:, right].double()
        votes.index_add_(0, group[sl], dy.sign() * mass[sl, None])
        means.index_add_(0, group[sl], dy * mass[sl, None])
    votes = votes.view(2, 25, -1)
    means = means.view(2, 25, -1)
    cost = torch.from_numpy(raw["sums"][:, :, :, 0].copy()).double().cuda()
    diff = cost[:, :, left] - cost[:, :, right]
    assert votes.abs().max() <= 1.00000001
    rows = []
    for k in range(25):
        valid = label == k
        other = torch.arange(25, device="cuda") != k
        d = diff[:, other][:, :, valid]
        v = votes[:, other][:, :, valid]
        mean = means[:, other][:, :, valid]
        orders = []
        for fold_id in (0, 1):
            f = fold_id
            o = 1 - f
            item = [
                stats(p, d[o])
                for p in (
                    v[f],
                    mean[f].sign(),
                    d[f].sign(),
                    d[f].sum(0).sign()[None, :].expand_as(d[o]),
                )
            ]
            limit = torch.stack(
                [
                    d[o].sum(0).abs().sum() / d[o].abs().sum(),
                    d[o].sign().sum(0).abs().sum() / d[o].numel(),
                    d.new_zeros(()),
                ]
            )
            orders.append(torch.stack([*item, limit]))
        rows.append(torch.stack(orders))
    res = torch.stack(rows).cpu().numpy()
    path = io.OUT / ("individual-" + role + ".npz")
    np.savez_compressed(
        path,
        values=res,
        photo_class=gl.numpy(),
        class_id=cls.numpy(),
        source_id=src.numpy(),
        query_index=np.arange(len(src)),
        fold=fold,
        pairs=torch.stack([left, right, label]).cpu().numpy(),
    )
    files = [
        __file__,
        PLAN,
        io.__file__,
        disjoint.__file__,
        freeze.__file__,
        io.fixed.__file__,
    ]
    meta = {
        "branch": BRANCH,
        "base_commit": commit,
        "seen": 0,
        "seed": 42,
        "role": role,
        "split": "sketchy_1",
        "gpu": torch.cuda.get_device_name(),
        "checkpoint": io.visual.CHECKPOINT_SHA,
        "coverage": io.COVERAGE,
        "inputs": base["tensors"],
        "aux": {"burden-cost": rh, "response-linear": ih},
        "keys": ["individual", "average", "cost", "static", "bound"],
        "metrics": ["weighted", "ordinal", "demeaned"],
        "sources": {Path(p).relative_to(io.ROOT).as_posix(): io.sha(p) for p in files},
        "sha256": io.sha(path),
    }
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    print("ready", role, path.stat().st_size, flush=True)


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2])
