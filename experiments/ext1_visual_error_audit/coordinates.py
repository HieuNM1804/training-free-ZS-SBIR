"""Frozen orthogonal basis controls for signed-root global and bilinear representations."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.ext1_visual_error_audit import capture as io
from experiments.ext1_visual_error_audit.mvp import bilinear, freeze, score

PLAN = io.ROOT / "docs/results/ext1-visual-error-audit/coordinates-protocol.md"
BRANCH = "research/frozen-coordinates-audit"


def basis(key):
    if key == "hadamard":
        x = torch.ones(1, 1, dtype=torch.double)
        for _ in range(9):
            x = torch.cat([torch.cat([x, x], 1), torch.cat([x, -x], 1)], 0)
        u = x / (512**0.5)
    else:
        assert key == "haar"
        rng = torch.Generator().manual_seed(42)
        z = torch.randn(512, 512, dtype=torch.double, generator=rng)
        q, r = torch.linalg.qr(z)
        u = q * r.diag().sign()
    u = u.contiguous()
    torch.testing.assert_close(
        u.T @ u, torch.eye(512, dtype=torch.double), atol=1e-12, rtol=0
    )
    code = hashlib.sha256(u.numpy().tobytes()).hexdigest()
    return u.cuda(), code


def direct(m, q, g, root, region):
    a = bilinear.full(m, q, region, root)
    b = bilinear.full(None, g, False, root)
    return a @ b.T


def check(m, q, g, u):
    idx = torch.arange(511, -1, -1, device=u.device)
    perm = torch.eye(512, dtype=torch.double, device=u.device)[:, idx] * torch.where(
        idx % 2 == 0, 1.0, -1.0
    )
    m, q, g = m[:5].double(), q[:5].double(), g[:36].double()
    torch.testing.assert_close((q @ u) @ (g @ u).T, q @ g.T, atol=1e-12, rtol=0)
    for is_local in (False, True):
        start = direct(m, q, g, False, is_local)
        for op in (u, perm):
            torch.testing.assert_close(
                direct(m @ op, q @ op, g @ op, False, is_local),
                start,
                atol=1e-10,
                rtol=0,
            )
        root = direct(m, q, g, True, is_local)
        torch.testing.assert_close(
            direct(m @ perm, q @ perm, g @ perm, True, is_local),
            root,
            atol=1e-10,
            rtol=0,
        )


def root_global(q, g):
    x = F.normalize(bilinear.signed_root(q), dim=1)
    y = F.normalize(bilinear.signed_root(g), dim=1)
    return (x @ y.T).square()


@torch.inference_mode()
def run(role, commit):
    io.setup()
    u, code = basis(role)
    mat, q, qm = bilinear.messages("sketch")
    photo, meta = freeze.source("photo")
    g = photo["visual"].cuda()
    check(mat, q, g, u)
    _, gl, src = io.labels()
    cls = gl[src]
    transformed = (g.double() @ u).float()
    data, errors = {}, {}
    keys = ["global", "moment"]
    if role == "hadamard":
        keys += ["native_global"]
    for key in keys:
        rows = []
        errors[key] = 0.0
        for lo in range(0, len(q), 64):
            sl = slice(lo, lo + 64)
            if key == "native_global":
                gm, qq = g, q[sl]
            else:
                gm, qq = transformed, (q[sl].double() @ u).float()
            local = key == "moment"
            if local:
                mm = (mat[sl].double() @ u).float()
                sim = bilinear.similarity(
                    "published_sketch", mm, qq, None, gm, None, None, None, None, None
                )
            else:
                mm = mat[sl]
                sim = root_global(qq, gm)
            if lo % 4096 == 0:
                ref = direct(mm[:6], qq[:6], gm[:32], True, local)
                torch.testing.assert_close(ref, sim[:6, :32], rtol=1e-5, atol=1e-5)
                errors[key] = max(errors[key], (ref - sim[:6, :32]).abs().max().item())
            assert sim.abs().max() <= 1.00001
            tgt = sim.gather(1, src[sl, None].cuda())
            ahead = (sim > tgt).sum(1)
            tie = (sim == tgt).sum(1)
            cpu = sim.cpu()
            m = score.evaluate.batched_metrics(cpu, cls[sl], gl, 0, 100)
            if lo % 4096 == 0:
                v = score.metrics.evaluate_batch(
                    list(zip(cpu, cls[sl], strict=True)), gl, 0, 100
                )
                torch.testing.assert_close(m, v, rtol=0, atol=1e-6)
            rows.append(
                torch.column_stack((m, ahead.cpu(), tie.cpu(), tgt[:, 0].cpu()))
            )
        a = torch.cat(rows)
        assert (
            a[:, 3].min() >= 1
            and (a[:, 2] + a[:, 3]).max() <= len(gl)
            and torch.isfinite(a).all()
        )
        data[key] = a.numpy()
        print(key, a.double().mean(0).tolist(), flush=True)

    f = io.OUT / ("coordinates-" + role + ".npz")
    np.savez_compressed(
        f,
        **data,
        class_id=cls.numpy(),
        photo_class=gl.numpy(),
        source_id=src.numpy(),
        query_index=np.arange(len(src)),
        basis=u.cpu().numpy(),
    )
    files = [
        __file__,
        PLAN,
        io.__file__,
        freeze.__file__,
        score.__file__,
        score.metrics.__file__,
        score.evaluate.__file__,
        io.fixed.__file__,
        io.visual.__file__,
        bilinear.__file__,
    ]
    info = {
        "branch": BRANCH,
        "base_commit": commit,
        "seen": 0,
        "split": "sketchy_1",
        "seed": 42,
        "role": role,
        "gpu": torch.cuda.get_device_name(),
        "coverage": io.COVERAGE,
        "inputs": meta["tensors"],
        "cache": qm,
        "columns": ["ap", "p100", "ahead", "tie", "source_score"],
        "checkpoint": io.visual.CHECKPOINT_SHA,
        "sources": {Path(p).relative_to(io.ROOT).as_posix(): io.sha(p) for p in files},
        "basis_sha": code,
        "keys": keys,
        "error": errors,
        "sha256": io.sha(f),
    }
    f.with_suffix(".json").write_text(json.dumps(info, indent=2))
    print("ready", role, f.stat().st_size, flush=True)


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2])
