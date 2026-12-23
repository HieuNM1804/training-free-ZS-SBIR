"""Measure cross-source class geometry of the interventions already evaluated."""

import json
import sys
from pathlib import Path

import numpy as np
import torch

from experiments.ext1_visual_error_audit import capture as io
from experiments.ext1_visual_error_audit import disjoint, individual
from experiments.ext1_visual_error_audit.mvp import freeze, paths, paths_eval

PLAN = io.ROOT / "docs/results/ext1-visual-error-audit/paths-geometry-protocol.md"


def means(x, index, w):
    return x.new_zeros((50, 512)).index_add_(0, index, x * w[:, None])


def class_shifts(s, g, left, right, label):
    difference = (s[:50] - s[50:]).view(2, 25, 512)
    result = []
    for k in range(25):
        allowed = label == k
        d = (
            difference[:, torch.arange(25, device="cuda") != k]
            @ (g[left[allowed]] - g[right[allowed]]).T
        )
        u = d.mean(1, keepdim=True)
        h = d - u
        e = torch.stack(
            [(d[0] * d[1]).mean(), (u[0] * u[1]).mean(), (h[0] * h[1]).mean()]
        )
        torch.testing.assert_close(e[0], e[1:].sum(), atol=1e-12, rtol=0)
        result.append(e)
    return torch.stack(result).cpu().numpy()


@torch.inference_mode()
def run(role, commit):
    io.setup()
    assert role in ("sketch", "photo")
    sketch, qm = paths_eval.collect("sketch")
    photo, gm = paths_eval.collect("photo")
    _, gl, src = io.labels()
    cls = gl[src]
    fold = disjoint.partition(src.numpy(), gl.numpy())
    old, digest = individual.auxiliary("individual-sketch")
    np.testing.assert_array_equal(old["fold"], fold)
    left, right, label = torch.tensor(old["pairs"], device="cuda")
    index = (25 * torch.tensor(fold)[src] + cls).cuda()
    w = (1.0 / (src.bincount()[src].double() * 50)).cuda()
    ids = src.cuda()
    grams, energies, check = [], [], []
    for key in paths.NAMES:
        q = sketch[key if role == "sketch" else "11"].cuda().double()
        g = photo[key if role == "photo" else "11"].cuda().double()
        rep = torch.cat([means(q, index, w), means(g[ids], index, w)])
        grams.append((rep @ rep.T).cpu().numpy())
        energies.append(class_shifts(rep, g, left, right, label))
        check.append((q * g[ids]).sum(1).cpu().numpy())
    f = io.OUT / ("paths-geometry-" + role + ".npz")
    np.savez_compressed(
        f,
        gram=np.stack(grams),
        energy=np.stack(energies),
        source_score=np.stack(check),
        source_id=src.numpy(),
        query_index=np.arange(len(src)),
        class_id=cls.numpy(),
        photo_class=gl.numpy(),
        fold=fold,
    )
    files = [
        __file__,
        PLAN,
        io.__file__,
        individual.__file__,
        disjoint.__file__,
        paths.__file__,
        paths_eval.__file__,
        freeze.__file__,
        io.fixed.__file__,
    ]
    meta = {
        "branch": paths.BRANCH,
        "base_commit": commit,
        "seen": 0,
        "seed": 42,
        "role": role,
        "split": "sketchy_1",
        "gpu": torch.cuda.get_device_name(),
        "coverage": io.COVERAGE,
        "checkpoint": io.visual.CHECKPOINT_SHA,
        "inputs": [qm, gm],
        "individual": digest,
        "order": paths.NAMES,
        "energy": ["total", "common", "specific"],
        "sources": {Path(p).relative_to(io.ROOT).as_posix(): io.sha(p) for p in files},
        "sha256": io.sha(f),
    }
    f.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    print("ready", role, f.stat().st_size, flush=True)


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2])
