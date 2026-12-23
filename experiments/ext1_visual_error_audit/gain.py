"""Cross-source preference change under already measured shifts of the direct write."""

import json
import sys
from pathlib import Path

import numpy as np
import torch

from experiments.ext1_visual_error_audit import capture as io
from experiments.ext1_visual_error_audit import disjoint, individual
from experiments.ext1_visual_error_audit.mvp import (
    affine,
    affine_eval,
    broadcast_bias_eval,
    broadcast_eval,
)

PLAN = io.ROOT / "docs/results/ext1-visual-error-audit/gain-protocol.md"


from experiments.ext1_visual_error_audit.paths_geometry import class_shifts, means

GROUPS = {
    "uniform": [("along", "plane", "100"), ("content", "B00", "100")],
    "original": [("native", "B11", "111"), ("constant", "000", "B00")],
}


@torch.inference_mode()
def run(role, commit):
    io.setup()
    assert role in GROUPS
    original, qm = broadcast_eval.collect("sketch")
    photo, gm = broadcast_eval.collect("photo")
    bias, bm = broadcast_bias_eval.collect("sketch")
    projected, am = affine_eval.collect("sketch")
    sketch = {
        **original,
        "B00": bias["B00"],
        "B11": bias["B11"],
        "plane": projected["plane"],
    }
    assert am["prior"] == bm["prior"] == qm["sha256"]
    _, gl, src = io.labels()
    cls = gl[src]
    fold = disjoint.partition(src.numpy(), gl.numpy())
    old, digest = individual.auxiliary("individual-sketch")
    np.testing.assert_array_equal(old["fold"], fold)
    left, right, label = torch.tensor(old["pairs"], device="cuda")
    index = (25 * torch.tensor(fold)[src] + cls).cuda()
    w = (1.0 / (src.bincount()[src].double() * 50)).cuda()
    ids = src.cuda()
    gallery = "100" if role == "uniform" else "111"
    g = photo[gallery].cuda().double()
    anchor = means(g[ids], index, w)
    energies, checks = [], []
    for test, before, after in GROUPS[role]:
        qi, qf = [sketch[k].cuda().double() for k in (before, after)]
        initial = means(qi, index, w)
        final = means(qf, index, w)

        def measure(x, y):
            return class_shifts(torch.cat([x, y]), g, left, right, label)

        e0 = measure(initial, anchor)
        e1 = measure(final, anchor)
        change = measure(final, initial)
        np.testing.assert_allclose(
            measure(means(qf - qi, index, w), torch.zeros_like(anchor)),
            change,
            atol=1e-11,
            rtol=0,
        )
        energies.append([e0, e1, change])
        checks.append([(x * g[ids]).sum(1).cpu().numpy() for x in (qi, qf)])
        print(test, np.array([e0, e1, change]).mean(1)[:, 2].round(9), flush=True)
    f = io.OUT / ("gain-" + role + ".npz")
    np.savez_compressed(
        f,
        energy=np.stack(energies),
        source_score=np.array(checks),
        source_id=src.numpy(),
        query_index=np.arange(len(src)),
        class_id=cls.numpy(),
        photo_class=gl.numpy(),
        fold=fold,
    )
    from experiments.ext1_visual_error_audit import paths_geometry

    files = [
        __file__,
        PLAN,
        io.__file__,
        individual.__file__,
        disjoint.__file__,
        paths_geometry.__file__,
        broadcast_eval.__file__,
        broadcast_bias_eval.__file__,
        affine_eval.__file__,
    ]
    meta = {
        "branch": affine.BRANCH,
        "base_commit": commit,
        "seen": 0,
        "seed": 42,
        "role": role,
        "split": "sketchy_1",
        "gpu": torch.cuda.get_device_name(),
        "coverage": io.COVERAGE,
        "checkpoint": io.visual.CHECKPOINT_SHA,
        "inputs": [qm, gm, bm, am],
        "individual": digest,
        "order": GROUPS[role],
        "gallery": gallery,
        "energy": ["total", "common", "specific"],
        "sources": {Path(p).relative_to(io.ROOT).as_posix(): io.sha(p) for p in files},
        "sha256": io.sha(f),
    }
    f.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    print("ready", role, f.stat().st_size, flush=True)


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2])
