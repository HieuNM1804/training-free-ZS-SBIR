"""Exact label-based upper limits for resolving only close inversions. No ranking is returned."""

import json
import sys
from pathlib import Path

import numpy as np
import torch

from experiments.ext1_visual_error_audit import capture as io
from experiments.ext1_visual_error_audit.mvp import freeze

PLAN = io.ROOT / "docs/results/ext1-visual-error-audit/support-bound-protocol.md"
BRANCH = "research/sketch-bilinear-evidence"
WIDTHS = [1e-4, 1e-3]


def upper(s, same, check):
    p = same.sum(1)
    k = int(p.max())
    j = torch.arange(1, k + 1, device=s.device)[None, :]
    pos = (-s).masked_fill(~same, float("inf")).sort(1).values[:, :k].double()
    neg = (-s).masked_fill(same, float("inf")).sort(1).values.double()
    mask = j <= p[:, None]
    out = []
    for eps in WIDTHS:
        # The strict comparison includes all ties among the correctable cases.
        compulsory = torch.searchsorted(neg, (pos - eps).contiguous(), right=False)
        ap = (j.double() / (j + compulsory) * mask).sum(1) / p
        if check:
            relevant = s[0, same[0]].double().sort(descending=True).values
            wrong = s[0, ~same[0]].double()
            direct = (wrong[None, :] > relevant[:, None] + eps).sum(1)
            torch.testing.assert_close(direct, compulsory[0, : len(direct)])
            exact = (
                j[0, : len(direct)].double() / (j[0, : len(direct)] + direct)
            ).mean()
            torch.testing.assert_close(exact, ap[0], atol=1e-12, rtol=0)
        out.append(ap)
    assert (out[1] >= out[0]).all()
    return torch.stack(out, 1)


@torch.inference_mode()
def run(commit):
    io.setup()
    sketch, sm = freeze.source("sketch")
    photo, pm = freeze.source("photo")
    assert sm["tensors"] == pm["tensors"]
    x, y = sketch["visual"].cuda(), photo["visual"].cuda()
    _, gl, src = io.labels()
    cls = gl[src]
    out = []
    for lo in range(0, len(x), 64):
        sl = slice(lo, lo + 64)
        sim = x[sl] @ y.T
        same = cls[sl, None].cuda() == gl[None, :].cuda()
        out.append(upper(sim, same, lo % 512 == 0).cpu())
    u = torch.cat(out).numpy()
    assert u.shape == (14179, 2) and u.min() > 0 and u.max() <= 1
    f = io.OUT / "support-bound.npz"
    np.savez_compressed(
        f, class_id=cls.numpy(), photo_class=gl.numpy(), source_id=src.numpy(), bound=u
    )
    sources = [__file__, PLAN, io.__file__, freeze.__file__, io.fixed.__file__]
    manifest = {
        "split": "sketchy_1",
        "seed": 42,
        "seen": 0,
        "branch": BRANCH,
        "base_commit": commit,
        "sha256": io.sha(f),
        "inputs": sm["tensors"],
        "checkpoint": io.visual.CHECKPOINT_SHA,
        "gpu": torch.cuda.get_device_name(),
        "coverage": io.COVERAGE,
        "sources": {
            Path(p).relative_to(io.ROOT).as_posix(): io.sha(p) for p in sources
        },
        "widths": WIDTHS,
    }
    f.with_suffix(".json").write_text(json.dumps(manifest, indent=2))
    print("ready", len(u), u.mean(0), flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
