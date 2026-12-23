"""Measure within- and across-domain class contrasts on distinct source halves."""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.ext1_visual_error_audit import capture as io
from experiments.ext1_visual_error_audit import disjoint
from experiments.ext1_visual_error_audit.mvp import bilinear, freeze, routed

BRANCH = "research/crossed-class-distances"
PLAN = io.ROOT / "docs/results/ext1-visual-error-audit/crossed-protocol.md"
KEYS = {
    "vectors": ["fixed", "static", "routed"],
    "matrices": ["global", "native_global", "published_sketch"],
}


def projection(x, local, kind, tri, scale):
    if local is None:
        y = x if kind == "global" else bilinear.signed_root(x)
        y = F.normalize(y, dim=1)
        result = y[:, tri[0]] * y[:, tri[1]] * scale
    else:
        result = bilinear.pack(local, tri, scale, True)
    return result


def summarize(a, b):
    # Rows ordered by domain, half, class. Double precision for class moments.
    bank = torch.cat([a, b])
    out = bank @ bank.T
    assert torch.isfinite(out).all() and out.diagonal().min() > 0
    return out.cpu().numpy()


def vector_run(ix, weights, src):
    q, _, qm = routed.features("sketch")
    g, _, gm = routed.features("photo")
    out, cos = [], []
    for k in KEYS["vectors"]:
        x = q[k].double()
        y = g[k][src].double()
        a = torch.zeros(50, 512, device="cuda", dtype=torch.double)
        b = torch.zeros_like(a)
        a.index_add_(0, ix, x * weights[:, None])
        b.index_add_(0, ix, y * weights[:, None])
        out.append(summarize(a, b))
        cos.append((x * y).sum(1).cpu().numpy())
    return out, cos, {"sketch": qm["reference"], "photo": gm["reference"]}


def matrix_run(ix, weights, src):
    m, q, qm = bilinear.messages("sketch")
    ph, meta = freeze.source("photo")
    assert qm["input"] == meta["tensors"]["sketch"]
    y = ph["visual"].cuda()[src].double()
    tri = torch.triu_indices(512, 512, device="cuda")
    scale = (1 + (tri[0] != tri[1]).double()).sqrt()
    out, cos = [], []
    for k in KEYS["matrices"]:
        a = torch.zeros(50, len(scale), device="cuda", dtype=torch.double)
        b = torch.zeros_like(a)
        chunks = []
        for lo in range(0, len(src), 64):
            sl = slice(lo, lo + 64)
            z = q[sl].double()
            local = m[sl].double() if k == "published_sketch" else None
            left = projection(z, local, k, tri, scale)
            right = projection(y[sl], None, k, tri, scale)
            if lo % 4096 == 0:
                xx = bilinear.full(
                    None if local is None else local[:4],
                    z[:4],
                    local is not None,
                    k != "global",
                )
                yy = bilinear.full(None, y[sl][:4], False, k != "global")
                torch.testing.assert_close(
                    left[:4] @ right[:4].T, xx @ yy.T, atol=1e-9, rtol=0
                )
                print(k, lo, flush=True)
            torch.testing.assert_close(
                left.norm(dim=1),
                torch.ones(len(z), device="cuda", dtype=torch.double),
                atol=1e-9,
                rtol=0,
            )
            torch.testing.assert_close(
                right.norm(dim=1),
                torch.ones(len(z), device="cuda", dtype=torch.double),
                atol=1e-9,
                rtol=0,
            )
            chunks.append((left * right).sum(1).cpu().numpy())
            # Compute means only for source halves used for post-retrieval diagnosis.
            a.index_add_(0, ix[sl], weights[sl, None] * left)
            b.index_add_(0, ix[sl], weights[sl, None] * right)
        out.append(summarize(a, b))
        cos.append(np.concatenate(chunks))
    return out, cos, meta["tensors"]


@torch.inference_mode()
def run(role, commit):
    io.setup()
    assert role in KEYS
    _, gl, src = io.labels()
    cls = gl[src]
    fold = disjoint.partition(src.numpy(), gl.numpy())
    ix = cls + 25 * torch.tensor(fold)[src]
    weights = 1.0 / (50.0 * src.bincount()[src].double())
    torch.testing.assert_close(
        torch.zeros(50, dtype=torch.double).index_add_(0, ix, weights),
        torch.ones(50, dtype=torch.double),
    )
    fn = matrix_run if role == "matrices" else vector_run
    gram, sim, tensors = fn(ix.cuda(), weights.cuda(), src.cuda())
    f = io.OUT / ("crossed-" + role + ".npz")
    np.savez_compressed(
        f,
        gram=np.stack(gram),
        source_score=np.stack(sim),
        fold=fold,
        class_id=cls.numpy(),
        source_id=src.numpy(),
        photo_class=gl.numpy(),
        query_index=np.arange(len(src)),
    )
    files = [
        __file__,
        PLAN,
        io.__file__,
        disjoint.__file__,
        freeze.__file__,
        bilinear.__file__,
        routed.__file__,
        io.fixed.__file__,
    ]
    log = {
        "branch": BRANCH,
        "base_commit": commit,
        "seen": 0,
        "seed": 42,
        "split": "sketchy_1",
        "role": role,
        "keys": KEYS[role],
        "gpu": torch.cuda.get_device_name(),
        "checkpoint": io.visual.CHECKPOINT_SHA,
        "inputs": tensors,
        "coverage": io.COVERAGE,
        "sha256": io.sha(f),
        "sources": {Path(p).relative_to(io.ROOT).as_posix(): io.sha(p) for p in files},
    }
    f.with_suffix(".json").write_text(json.dumps(log, indent=2))
    print("ready", role, f.stat().st_size, flush=True)


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2])
