"""Independent source IDs in the orientation diagnostic. No changes to retrieval."""
from pathlib import Path
import json
import sys

import numpy as np
import torch

from experiments.ext1_visual_error_audit import capture as io, trajectory
from experiments.ext1_visual_error_audit.mvp import freeze

PLAN = io.ROOT / "docs/results/ext1-visual-error-audit/disjoint-protocol.md"


def partition(src, gl):
    unique = np.unique(src)
    rng = np.random.default_rng(42)
    fold = np.full(len(gl), 2, dtype=np.int64)
    for k in range(25):
        ids = unique[gl[unique] == k]
        assert len(ids) == 100
        ids = rng.permutation(ids)
        fold[ids[:50]] = 0
        fold[ids[50:]] = 1
    assert np.all(fold[src] != 2) and (fold == 2).sum() == 14600
    return fold


def overlap(ref, fold):
    keys = [set() for _ in range(3)]
    for row, k in zip(ref.numpy(), fold, strict=True):
        keys[k].add(row.tobytes())
    return {label: len(keys[a] & keys[b]) for a, b, label in [(0, 1, "AB"), (0, 2, "AE"), (1, 2, "BE")]}


@torch.inference_mode()
def run(kind, revision):
    io.setup()
    assert kind in ("patch", "cls")
    q, qm = trajectory.read("sketch", kind)
    g, gm = trajectory.read("photo", kind)
    _, gl, src = io.labels()
    lab = gl[src]
    fold = partition(src.numpy(), gl.numpy())
    common = freeze.source("photo")[0]["visual"]
    duplicates = overlap(common, fold)
    side = torch.tensor(fold)
    loc = 25 * side + gl
    # Every gallery row contributes once. Repeated drawings share their source's weight.
    gw = torch.zeros(75, len(gl), dtype=torch.double)
    gw[loc, torch.arange(len(gl))] = 1
    qw = torch.zeros(50, len(src), dtype=torch.double)
    qw[loc[src], torch.arange(len(src))] = 1/src.bincount()[src].double()
    torch.testing.assert_close(qw.sum(1), gw[:50].sum(1), rtol=0, atol=1e-9)
    assert (gw[:50].sum(1) == 50).all() and gw.sum(0).min() == 1
    gw, qw = gw.cuda(), qw.cuda()
    gw /= gw.sum(1, keepdim=True)
    qw /= qw.sum(1, keepdim=True)
    gram = []
    for x, y in zip(q, g, strict=True):
        values = torch.cat((qw @ x.cuda().double(), gw @ y.cuda().double()))
        gram.append((values @ values.T).reshape(5, 25, 5, 25))
    f = io.OUT / ("disjoint-" + kind + ".npz")
    np.savez_compressed(f, gram=torch.stack(gram).cpu().numpy(), fold=fold, class_id=lab.numpy(),
                        source_id=src.numpy(), photo_class=gl.numpy())
    files = [__file__, io.__file__, trajectory.__file__, freeze.__file__, PLAN]
    meta = dict(branch="research/sbir-gate-covariance", base_commit=revision, split="sketchy_1",
                seen=0, seed=42, kind=kind, inputs=[qm, gm], sha256=io.sha(f), overlap=duplicates,
                coverage=io.COVERAGE, stages=trajectory.STAGES[:len(q)], gpu=torch.cuda.get_device_name(),
                checkpoint=io.visual.CHECKPOINT_SHA, keys=["qA", "qB", "pA", "pB", "extra"],
                sources={Path(k).relative_to(io.ROOT).as_posix():io.sha(k) for k in files})
    f.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    print("ready", kind, f.stat().st_size, duplicates, flush=True)


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2])
