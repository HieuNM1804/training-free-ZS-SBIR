"""Compute the fixed readout from CLS and positional parameters with no input image."""

import json
import sys
from pathlib import Path

import numpy as np
import torch

from experiments.ext1_visual_error_audit import audit, direction_pairs
from experiments.ext1_visual_error_audit import capture as io
from experiments.ext1_visual_error_audit.mvp import freeze

BRANCH = "research/content-free-response"
PLAN = io.ROOT / "docs/results/ext1-visual-error-audit/content-free-protocol.md"


def reference():
    ck = next(
        Path("/kaggle/input/datasets/nguynminhhiuu/clipvit32").rglob("ViT-B-32.pt")
    )
    reader = io.visual.VisualReadouts(ck)
    vis = reader.visual
    pos = vis.positional_embedding.clone()
    assert pos.shape == (50, 768)
    pos[0] += vis.class_embedding
    z = vis.ln_pre(pos)[:, None, :]
    for layer in reader.blocks[:-1]:
        z = layer(z)
    b = io.fixed.read(reader, z[1:], io.fixed.filters(reader))[0]
    assert (
        b.shape == (512,) and abs(float(b.norm()) - 1.0) < 1e-6 and not b.requires_grad
    )
    return b.double()


def attribute(q, g, h, b, gl, cls):
    hg = g.double() @ b
    rows = []
    for i in range(0, len(q), 64):
        sl = slice(i, i + 64)
        s = q[sl] @ g.T
        same = cls[sl, None] == gl[None, :]
        weight, cost = direction_pairs.inverted(s, same)
        pos = same.double() / same.sum(1, keepdim=True)
        neg = (~same).double() / (~same).sum(1, keepdim=True)
        terms = [cost]
        for w in (pos - neg, -weight):
            gg = w @ g.double()
            terms.extend([(gg * q[sl].double()).sum(1), h[sl] * (w @ hg)])
            if i == 0:
                torch.testing.assert_close(
                    h[sl] * (w @ hg),
                    ((h[sl, None] * hg[None, :]) * w).sum(1),
                    atol=1e-10,
                    rtol=0,
                )
        rows.append(torch.column_stack(terms).cpu())
    return torch.cat(rows).numpy(), hg.cpu().numpy()


@torch.inference_mode()
def run(role, commit):
    io.setup()
    b = reference()
    old, meta = freeze.source(role)
    x = old["visual"].cuda()
    align = x.double() @ b
    torch.testing.assert_close(align[0], x[0].double() @ b, atol=1e-10, rtol=0)
    assert align.abs().max() <= 1.00001
    _, gl, src = io.labels()
    cls = gl[src]
    data = {}
    if role == "sketch":
        gallery = freeze.source("photo")[0]["visual"].cuda()
        data["attribution"], data["photo_check"] = attribute(
            x, gallery, align, b, gl.cuda(), cls.cuda()
        )
    f = io.OUT / ("content-free-" + role + ".npz")
    np.savez_compressed(
        f,
        **data,
        b=b.cpu().numpy(),
        align=align.cpu().numpy(),
        class_id=cls.numpy(),
        source_id=src.numpy(),
        photo_class=gl.numpy(),
        query_index=np.arange(len(src)),
    )
    files = [
        __file__,
        PLAN,
        io.__file__,
        freeze.__file__,
        direction_pairs.__file__,
        audit.__file__,
        io.fixed.__file__,
        io.visual.__file__,
    ]
    record = {
        "branch": BRANCH,
        "base_commit": commit,
        "role": role,
        "seed": 42,
        "seen": 0,
        "split": "sketchy_1",
        "gpu": torch.cuda.get_device_name(),
        "coverage": io.COVERAGE,
        "checkpoint": io.visual.CHECKPOINT_SHA,
        "inputs": meta["tensors"],
        "sha256": io.sha(f),
        "columns": ["cost", "margin", "margin_on_b", "harm", "harm_on_b"],
        "sources": {Path(p).relative_to(io.ROOT).as_posix(): io.sha(p) for p in files},
    }
    f.with_suffix(".json").write_text(json.dumps(record, indent=2))
    print("ready", role, f.stat().st_size, flush=True)


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2])
