"""Exact telescoping contributions to cross-fold class-specific shifts on wrong gallery pairs."""

import json
import sys
from pathlib import Path

import numpy as np
import torch

from experiments.ext1_visual_error_audit import capture as io
from experiments.ext1_visual_error_audit import disjoint, individual, trajectory
from experiments.ext1_visual_error_audit.mvp import freeze

PLAN = io.ROOT / "docs/results/ext1-visual-error-audit/preference-path-protocol.md"


def means(x, t, mass):
    return (
        x.new_zeros((50, x.shape[1]))
        .index_add_(0, t, x * mass[:, None])
        .view(2, 25, -1)
    )


def basis(fixed, g, left, right, label):
    # For each gallery class and opposite fold, accumulate the signed linear functional.
    rows = []
    for k in range(25):
        ix = label == k
        other = torch.arange(25, device="cuda") != k
        delta = g[left[ix]] - g[right[ix]]
        score = fixed[:, other] @ delta.T
        score = score - score.mean(1, keepdim=True)
        psi = g.new_zeros(2, 25, g.shape[1])
        psi[:, other] = (score.flip(0) @ delta) / (2 * score.shape[1] * score.shape[2])
        torch.testing.assert_close(
            psi.sum(1), torch.zeros_like(psi[:, 0]), atol=1e-10, rtol=0
        )
        torch.testing.assert_close(
            (psi * fixed).sum(), (score[0] * score[1]).mean(), atol=1e-12, rtol=0
        )
        rows.append(psi)
    return torch.stack(rows)


@torch.inference_mode()
def run(role, commit):
    io.setup()
    assert role in ("sketch", "photo")
    data, meta = freeze.source("sketch")
    gallery, pm = freeze.source("photo")
    assert meta["tensors"] == pm["tensors"]
    raw, sha = individual.auxiliary("individual-sketch")
    _, gl, src = io.labels()
    cls = gl[src]
    fold = disjoint.partition(src.numpy(), gl.numpy())
    np.testing.assert_array_equal(fold, raw["fold"])
    left, right, label = torch.tensor(raw["pairs"], device="cuda")
    t = (cls + 25 * torch.from_numpy(fold)[src]).cuda()
    mass = 1.0 / (50 * src.bincount()[src].cuda().double())
    ids = src.cuda()
    y = gl.cuda()
    q = data["visual"].cuda().double()
    g = gallery["visual"].cuda().double()
    fixed = means(q - g[ids], t, mass)
    psi = basis(fixed, g, left, right, label)
    c = cls.cuda()
    total = g.new_zeros(25, 512).index_add_(0, y, g)
    sizes = y.bincount()[:, None].double()
    direction = total / sizes - (total.sum(0, keepdim=True) - total) / (len(g) - sizes)
    track, tm = trajectory.read(role, "patch")
    assert track.shape == (23, len(q) if role == "sketch" else len(g), 512)
    torch.testing.assert_close(
        track[-1].cuda().double(), q if role == "sketch" else g, rtol=0, atol=1e-6
    )
    changes = []
    margins = []
    for j, v in enumerate(track):
        item = v.cuda().double()
        z = item if role == "sketch" else item[ids]
        m = means(z, t, mass)
        changes.append(
            ((psi * m[None]).sum((1, 2, 3)) * (1 if role == "sketch" else -1)).cpu()
        )
        gap = (z * direction[c]).sum(1)
        margins.append(g.new_zeros(25).index_add_(0, c, gap).cpu())
        if j == 22:
            approx = z[:4] @ g.T
            hit = c[:4, None] == y[None, :]
            direct = (approx * hit).sum(1) / hit.sum(1) - (approx * (~hit)).sum(1) / (
                ~hit
            ).sum(1)
            torch.testing.assert_close(gap[:4], direct, atol=1e-9, rtol=0)
    f = io.OUT / ("preference-path-" + role + ".npz")
    np.savez_compressed(
        f,
        parts=torch.stack(changes).numpy(),
        margin=torch.stack(margins).numpy(),
        end=(psi * fixed[None]).sum((1, 2, 3)).cpu().numpy(),
        class_id=cls.numpy(),
        photo_class=gl.numpy(),
        source_id=src.numpy(),
        query_index=np.arange(len(src)),
        fold=fold,
    )
    files = [
        __file__,
        PLAN,
        io.__file__,
        trajectory.__file__,
        individual.__file__,
        disjoint.__file__,
        freeze.__file__,
        io.fixed.__file__,
    ]
    record = {
        "branch": individual.BRANCH,
        "base_commit": commit,
        "seen": 0,
        "seed": 42,
        "role": role,
        "split": "sketchy_1",
        "gpu": torch.cuda.get_device_name(),
        "coverage": io.COVERAGE,
        "checkpoint": io.visual.CHECKPOINT_SHA,
        "inputs": meta["tensors"],
        "individual_sha": sha,
        "trajectory": tm,
        "stages": trajectory.STAGES[:23],
        "sources": {Path(p).relative_to(io.ROOT).as_posix(): io.sha(p) for p in files},
        "sha256": io.sha(f),
    }
    f.with_suffix(".json").write_text(json.dumps(record, indent=2))
    print("ready", role, f.stat().st_size, flush=True)


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2])
