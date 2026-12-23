"""Reciprocal tests of preference for incorrect photo pairs. No retrieval changes."""

import json
import sys
from pathlib import Path

import numpy as np
import torch

from experiments.ext1_visual_error_audit import capture as io
from experiments.ext1_visual_error_audit import disjoint, individual
from experiments.ext1_visual_error_audit.individual import auxiliary, pairs, stats
from experiments.ext1_visual_error_audit.mvp import freeze

PLAN = io.ROOT / "docs/results/ext1-visual-error-audit/reversal-protocol.md"


def evaluate(role, src, gl, fold, g, left, right, data):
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
    return votes, means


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
    votes, q = evaluate("sketch", src, gl, fold, g, left, right, data)
    source, p = evaluate("source", src, gl, fold, g, left, right, data)
    assert role in ("sketch", "source")
    target = q if role == "sketch" else p
    output = []
    parts = []
    for k in range(25):
        valid = label == k
        other = torch.arange(25, device="cuda") != k
        d = (q - p)[:, other][:, :, valid]
        common = d.mean(1, keepdim=True)
        rest = d - common
        energies = torch.stack(
            [
                (d[0] * d[1]).mean(),
                (common[0] * common[1]).mean(),
                (rest[0] * rest[1]).mean(),
            ]
        )
        torch.testing.assert_close(energies[0], energies[1:].sum(), atol=1e-12, rtol=0)
        parts.append(energies)
        scores = []
        for j in (0, 1):
            goal = target[1 - j, other][:, valid]
            scores.append(
                torch.stack(
                    [stats(pred[j, other][:, valid], goal) for pred in (votes, source)]
                )
            )
        output.append(torch.stack(scores))
    f = io.OUT / ("reversal-" + role + ".npz")
    np.savez_compressed(
        f,
        scores=torch.stack(output).cpu().numpy(),
        energy=torch.stack(parts).cpu().numpy(),
        class_id=cls.numpy(),
        photo_class=gl.numpy(),
        source_id=src.numpy(),
        query_index=np.arange(len(src)),
        fold=fold,
        pairs=torch.stack([left, right, label]).cpu().numpy(),
    )
    files = [
        __file__,
        PLAN,
        io.__file__,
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
        "inputs": base["tensors"],
        "aux": {"burden-cost": rh, "response-linear": ih},
        "energy": ["total", "common", "specific"],
        "metrics": ["weighted", "ordinal", "demeaned"],
        "sources": {Path(x).relative_to(io.ROOT).as_posix(): io.sha(x) for x in files},
        "sha256": io.sha(f),
    }
    f.with_suffix(".json").write_text(json.dumps(record, indent=2))
    print("ready", role, f.stat().st_size, flush=True)


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2])
