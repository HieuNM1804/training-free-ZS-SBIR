"""One sketch Gram matrix and a rank-one photo descriptor, with order and normalization controls."""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.ext1_visual_error_audit import capture as io
from experiments.ext1_visual_error_audit.mvp import freeze, score

BRANCH = "research/sketch-bilinear-evidence"
PLAN = io.ROOT / "docs/results/ext1-visual-error-audit/bilinear-protocol.md"
GROUPS = {
    "transfer": ("sketch", "photo", "global", "fixed"),
    "base": ("symmetric", "published", "published_sketch"),
}


def messages(role):
    v, old, op, meta = freeze.cached(role)
    op = {k: t.double() for k, t in op.items()}
    groups = []
    for i in range(0, len(v), 64):
        sl = slice(i, i + 64)
        val = v[sl].cuda().double()
        a = old["attention"][sl].cuda().double()
        local = (a[..., None] * val).transpose(1, 2).reshape(len(val), 49, 768)
        z = freeze.linear(local, op)
        if i == 0:
            torch.testing.assert_close(
                z.sum(1), freeze.pool(val, a, op), atol=1e-9, rtol=1e-9
            )
            alone = freeze.linear(local[:1], op)
            torch.testing.assert_close(alone, z[:1], atol=1e-10, rtol=1e-10)
        unit = z / z.sum(1).norm(dim=1, keepdim=True)[:, None, :]
        groups.append(unit.float().cpu())
    m = torch.cat(groups).cuda()
    f = old["visual"].cuda()
    assert m.shape == (len(f), 49, 512)
    torch.testing.assert_close(m.sum(1), f, atol=2e-6, rtol=0)
    return m, f, meta


def signed_root(x):
    return x.sign() * x.abs().sqrt()


def norm(m):
    out = []
    for x in m.split(256):
        out.append((x @ x.transpose(1, 2)).flatten(1).norm(dim=1))
    r = torch.cat(out)
    assert r.min() > 0
    return r


def full(m, f, pooled, root):
    a = m.transpose(1, 2) @ m if pooled else f[:, :, None] * f[:, None, :]
    if root:
        a = signed_root(a)
    return F.normalize(a.flatten(1), dim=1)


def pack(m, triangle, coeff, root):
    raw = m.transpose(1, 2) @ m
    z = raw[:, triangle[0], triangle[1]]
    if root:
        z = signed_root(z)
    return F.normalize(z * coeff, dim=1)


def bank(gm, triangle, coeff, root):
    output = gm.new_empty((len(gm), len(coeff)))
    for i in range(0, len(gm), 64):
        sl = slice(i, i + 64)
        output[sl] = pack(gm[sl], triangle, coeff, root)
    return output


def similarity(key, m, f, gm, g, qn, gn, triangle, coeff, right):
    if key == "fixed":
        return f @ g.T
    if key == "global":
        return (f @ g.T).square()
    if key == "sketch":
        v = (m.flatten(0, 1) @ g.T).reshape(len(m), 49, len(g))
        return v.square().sum(1) / qn[:, None]
    if key == "photo":
        v = (f @ gm.flatten(0, 1).T).reshape(len(m), len(g), 49)
        return v.square().sum(2) / gn[None, :]
    if key == "published_sketch":
        # Signed square root factorizes for a rank-one outer product.
        mat = F.normalize(signed_root(m.transpose(1, 2) @ m).flatten(1), dim=1).view(
            -1, 512, 512
        )
        r = F.normalize(signed_root(g), dim=1)
        parts = []
        for batch in r.split(1024):
            parts.append(((mat @ batch.T) * batch.T).sum(1))
        return torch.cat(parts, dim=1)
    assert key in ("symmetric", "published") and right is not None
    left = pack(m, triangle, coeff, key == "published")
    return torch.cat([left @ part.T for part in right.split(4096)], dim=1)


def validate(key, sim, m, f, gm, g):
    if key == "fixed":
        ref = f[:4] @ g[:16].T
    else:
        root = key in ("published", "published_sketch")
        left = full(m[:4], f[:4], key not in ("global", "photo"), root)
        right = full(gm[:16], g[:16], key in ("photo", "symmetric", "published"), root)
        ref = left @ right.T
    torch.testing.assert_close(sim[:4, :16], ref, atol=1e-5, rtol=1e-5)
    return (sim[:4, :16] - ref).abs().max().item()


@torch.inference_mode()
def run(group, commit):
    io.setup()
    torch.cuda.reset_peak_memory_stats()
    assert group in GROUPS
    qmat, q, qm = messages("sketch")
    gmat, g, pm = messages("photo")
    qnorm, gnorm = norm(qmat), norm(gmat)
    triangle = torch.triu_indices(512, 512, device="cuda")
    coeff = (1 + (triangle[0] != triangle[1]).float()).sqrt()
    assert len(coeff) == 131328
    _, gl, src = io.labels()
    cls = gl[src]
    assert len(q) == len(cls) == 14179 and len(g) == len(gl) == 17100
    print("ready for ranking", group, torch.cuda.memory_allocated() / 2**20, flush=True)
    data, times, checks = {}, {}, {}
    for key in GROUPS[group]:
        start = time.perf_counter()
        if key in ("symmetric", "published"):
            torch.cuda.empty_cache()
            right = bank(gmat, triangle, coeff, key == "published")
        else:
            right = None
        rows = []
        for lo in range(0, len(q), 64):
            sl = slice(lo, lo + 64)
            sim = similarity(
                key, qmat[sl], q[sl], gmat, g, qnorm[sl], gnorm, triangle, coeff, right
            )
            if lo == 0:
                checks[key] = validate(key, sim, qmat, q, gmat, g)
            assert sim.abs().max() <= 1.0001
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
        times[key] = time.perf_counter() - start
        del right
    f = io.OUT / ("bilinear-" + group + ".npz")
    np.savez_compressed(
        f,
        **data,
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
        score.__file__,
        io.fixed.__file__,
        io.visual.__file__,
        score.metrics.__file__,
        score.evaluate.__file__,
    ]
    log = {
        "split": "sketchy_1",
        "seen": 0,
        "group": group,
        "seed": 42,
        "branch": BRANCH,
        "base_commit": commit,
        "sha256": io.sha(f),
        "gpu": torch.cuda.get_device_name(),
        "columns": ["ap", "p100", "ahead", "tie", "source_score"],
        "keys": GROUPS[group],
        "elapsed": times,
        "validation": checks,
        "peak_mib": torch.cuda.max_memory_allocated() / 2**20,
        "inputs": {"sketch": qm, "photo": pm},
        "sources": {Path(x).relative_to(io.ROOT).as_posix(): io.sha(x) for x in files},
        "checkpoint": io.visual.CHECKPOINT_SHA,
        "coverage": io.COVERAGE,
    }
    f.with_suffix(".json").write_text(json.dumps(log, indent=2))
    print("ready", group, f.stat().st_size, flush=True)


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2])
