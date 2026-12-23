"""Class mean length vs orientation in the measured gap. Aggregate inner products only."""
from pathlib import Path
import json
import sys
import torch
import numpy as np
from experiments.ext1_visual_error_audit import capture as io, trajectory
from experiments.ext1_visual_error_audit.mvp import freeze


PLAN = ("At the patch readout before block 11, after attention, and after the MLP, plus final CLS, "
        "decompose loss of class margin into changes in centered class-mean length and direction. "
        "Photographic reference is the source weighted once per query. Use exactly the non-source "
        "positive vs wrong contrast. Repeat with equal weight per source. No encoder or rank changes.")


def gram(q, g, src, lab, gl, weights):
    # Each row for a class contains only summary statistics of previously encoded images.
    y = g[src]
    means, counts = [], []
    for k in range(25):
        row = lab == k
        count = weights[row].sum()
        w = weights[row] / count
        xk = w @ q[row]
        yk = w @ y[row]
        mask = gl == k
        target = (g[mask].sum(0) - yk) / (mask.sum() - 1) - g[~mask].mean(0)
        means.append(torch.stack([xk, yk, target]))
        counts.append(count)
    matrix = torch.stack(means).transpose(0, 1).reshape(-1, 512)
    return (matrix @ matrix.T).reshape(3, 25, 3, 25), torch.stack(counts)


@torch.inference_mode()
def run(kind, revision):
    io.setup()
    assert kind in ("patch", "cls")
    q, qm = trajectory.read("sketch", kind)
    g, gm = trajectory.read("photo", kind)
    _, gl, src = io.labels()
    lab = gl[src]
    src, lab, gl = src.cuda(), lab.cuda(), gl.cuda()
    one = torch.ones_like(src, dtype=torch.double)
    weights = [one, one / src.bincount()[src]]
    parts, size = [], []
    stages = ["mlp10", "attention11", "mlp11"] if kind == "patch" else ["mlp12"]
    for stage in stages:
        i = trajectory.STAGES.index(stage)
        a, b = q[i].cuda().double(), g[i].cuda().double()
        result = [gram(a, b, src, lab, gl, w) for w in weights]
        parts.append(torch.stack([v[0] for v in result]))
        size.append(torch.stack([v[1] for v in result]))
    f = io.OUT / ("orientation-" + kind + ".npz")
    np.savez_compressed(f, gram=torch.stack(parts).cpu().numpy(), count=torch.stack(size).cpu().numpy(),
                        class_id=lab.cpu().numpy(), source_id=src.cpu().numpy(), photo_class=gl.cpu().numpy())
    files = [__file__, io.__file__, trajectory.__file__, freeze.__file__]
    meta = dict(branch="research/sbir-gate-covariance", base_commit=revision, split="sketchy_1",
                seen=0, seed=42, kind=kind, inputs=[qm, gm], sha256=io.sha(f),
                coverage=io.COVERAGE, stages=stages, plan=PLAN, gpu=torch.cuda.get_device_name(),
                checkpoint=io.visual.CHECKPOINT_SHA, keys=["sketch", "source", "class_margin"],
                weights=["query", "source"],
                sources={Path(k).relative_to(io.ROOT).as_posix():io.sha(k) for k in files})
    f.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    print("ready", kind, f.stat().st_size, flush=True)


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2])
