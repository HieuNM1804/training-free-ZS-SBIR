"""Count every cross-class reversal with original ranks and the evaluator's tie groups."""

import json
import sys
from pathlib import Path

import numpy as np
import torch
import triton
import triton.language as tl

from experiments.ext1_visual_error_audit import audit, gain
from experiments.ext1_visual_error_audit import capture as io
from experiments.ext1_visual_error_audit.mvp import (
    affine,
    affine_eval,
    broadcast_bias_eval,
    broadcast_eval,
)

PLAN = io.ROOT / "docs/results/ext1-visual-error-audit/flips-protocol.md"


@triton.jit
def _flips(
    A,
    B,
    W0,
    W1,
    Result,
    offset,
    count,
    positive,
    G: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
):
    # Within a query class every row shares the same set of relevant photos.
    i = tl.program_id(0) * M + tl.arange(0, M)
    j = tl.program_id(1) * N + tl.arange(0, N)
    ip = i < positive
    jp = (j < G) & ((j < offset) | (j >= offset + positive))
    fixed = tl.full((M, N), 0.0, tl.float64)
    new = tl.full((M, N), 0.0, tl.float64)
    persist = tl.full((M, N), 0.0, tl.float64)
    clean = tl.full((M, N), 0.0, tl.float64)
    wrong = tl.full((M, N), 0.0, tl.float64)
    for t in range(count):
        x = tl.load(A + t * G + offset + i, mask=ip, other=0)
        y = tl.load(B + t * G + offset + i, mask=ip, other=0)
        z = tl.load(A + t * G + j, mask=jp, other=0)
        w = tl.load(B + t * G + j, mask=jp, other=0)
        old = x[:, None] > z[None, :]
        after = y[:, None] > w[None, :]
        strict = ((x[:, None] & 65535) != (z[None, :] & 65535)) & (
            (y[:, None] & 65535) != (w[None, :] & 65535)
        )
        u = tl.load(W0 + t * positive + i, mask=ip, other=0.0)
        v = tl.load(W1 + t * positive + i, mask=ip, other=0.0)
        good = old & (~after)
        bad = (~old) & after
        fixed += tl.where(good, u[:, None], 0.0)
        new += tl.where(bad, v[:, None], 0.0)
        persist += tl.where(old & after, (u - v)[:, None], 0.0)
        clean += tl.where(good & strict, u[:, None], 0.0)
        wrong += tl.where(bad & strict, v[:, None], 0.0)
    idx = i[:, None] * G + j[None, :]
    valid = ip[:, None] & jp[None, :]
    keep = ip[:, None] & (j[None, :] < G)
    size = positive * G
    tl.store(Result + idx, tl.where(valid, fixed, 0.0), mask=keep)
    tl.store(Result + idx + size, tl.where(valid, new, 0.0), mask=keep)
    tl.store(Result + idx + 2 * size, tl.where(valid, persist, 0.0), mask=keep)
    tl.store(Result + idx + 3 * size, tl.where(valid, clean, 0.0), mask=keep)
    tl.store(Result + idx + 4 * size, tl.where(valid, wrong, 0.0), mask=keep)


def tiles(old, after, start, p):
    h, n = old.shape
    assert (h, n) == after.shape and old.is_contiguous() and after.is_contiguous()

    def unit(a):
        return ((a[:, start : start + p] >> 16).double() * p).reciprocal().contiguous()

    weights = (unit(old), unit(after))

    def run(rows, cols):
        result = torch.empty((5, p, n), dtype=torch.float64, device="cuda")
        grid = (triton.cdiv(p, rows), triton.cdiv(n, cols))
        _flips[grid](
            old, after, *weights, result, start, h, p, n, rows, cols, num_warps=8
        )
        return result

    out = run(16, 64)
    assert torch.equal(out, run(8, 128))
    return out


def direct(a, b, start, p):
    w = torch.arange(a.shape[1], device=a.device)
    valid = (w < start) | (w >= start + p)
    u = a[:, start : start + p, None]
    v = b[:, start : start + p, None]
    first = u > a[:, None, :]
    second = v > b[:, None, :]
    strict = ((u % 65536) != (a[:, None, :] % 65536)) & (
        (v % 65536) != (b[:, None, :] % 65536)
    )
    c = (first & ~second & valid) / ((u >> 16).double() * p)
    n = (~first & second & valid) / ((v >> 16).double() * p)
    change = (first & second & valid) * (
        1 / ((u >> 16).double() * p) - 1 / ((v >> 16).double() * p)
    )
    return torch.stack([x.sum(0) for x in (c, n, change, c * strict, n * strict)])


def validate():
    # Non-multiple tile dimensions, deliberate ties and switches in both directions.
    torch.manual_seed(42)

    def fake():
        vals = torch.randint(0, 17, (9, 247), device="cuda")
        ranks = vals.argsort(1).argsort(1) + 1
        return ((ranks << 16) + vals).int()

    a, b = fake(), fake()
    torch.testing.assert_close(
        tiles(a, b, 23, 19), direct(a, b, 23, 19), rtol=0, atol=1e-12
    )


def ranks(q, g, cls, gl, perm):
    rows = []
    ap = []
    checks = []
    for lo in range(0, len(q), 64):
        sim = q[lo : lo + 64] @ g.T
        checks.append(sim.cpu())
        r = audit.order(sim).cuda().long()
        z = ((sim + 1) * 0.5).clamp(min=torch.finfo(torch.float32).eps, max=1.0)
        order = r.argsort(1)
        d = z.gather(1, order)
        assert (d[:, 1:] <= d[:, :-1]).all()
        equal = torch.zeros_like(r)
        equal[:, 1:] = (d[:, 1:] != d[:, :-1]).cumsum(1)
        level = equal.gather(1, r - 1)
        hit = gl[order] == cls[lo : lo + 64, None]
        precision = hit.cumsum(1).double() / torch.arange(1, len(gl) + 1, device="cuda")
        ap.append(((precision * hit).sum(1) / hit.sum(1)).cpu())
        rows.append(((r << 16) + level).int()[:, perm])
    return torch.cat(rows), torch.cat(ap), torch.cat(checks)


def compute(a, b, ap0, ap1, cls, gl):
    sizes = gl.bincount().cpu().tolist()
    limits = [0] + np.cumsum(sizes).tolist()
    n = len(gl)
    strict = torch.empty((2, n, n), device="cuda", dtype=torch.float64)
    bypair = torch.zeros((25, 25, 5), device="cuda", dtype=torch.float64)
    checks = []
    for c, p in enumerate(sizes):
        idx = torch.where(cls == c)[0]
        start = limits[c]
        x = a[idx]
        y = b[idx]
        if c in (0, 12, 24):
            lo = start
            # Compare one real query against the full gallery independently, including ties.
            v = direct(x[:1], y[:1], lo, p)
            t = tiles(x[:1], y[:1], lo, p)
            torch.testing.assert_close(t, v, rtol=0, atol=1e-12)
            checks.append(float((t - v).abs().max()))
            del t, v
        z = tiles(x, y, start, p)
        strict[:, start : start + p] = z[3:]
        summed = z.sum(1)
        for j, count in enumerate(sizes):
            bypair[c, j] = summed[:, limits[j] : limits[j] + count].sum(1)
        d = bypair[c].sum(0)
        ids = idx.cpu()
        torch.testing.assert_close(
            (d[0] - d[1] + d[2]).cpu(), (ap1[ids] - ap0[ids]).sum(), atol=1e-8, rtol=0
        )
        del z
        if c % 5 == 0:
            print("class", c, flush=True)
    groups = torch.zeros((25, 25, 2), device="cuda", dtype=torch.float64)
    for c in range(25):
        for j in range(c):
            i0, i1 = limits[c : c + 2]
            j0, j1 = limits[j : j + 2]
            left = strict[:, i0:i1, j0:j1]
            right = strict[:, j0:j1, i0:i1].transpose(-2, -1)
            groups[c, j, 0] = torch.minimum(left[0], right[0]).sum()
            groups[c, j, 1] = torch.minimum(
                left[0] + right[1], right[0] + left[1]
            ).sum()
    return bypair.cpu().numpy(), groups.cpu().numpy(), np.array(checks)


@torch.inference_mode()
def run(role, commit):
    io.setup()
    validate()
    print("tested", role, flush=True)
    sketch, qm = broadcast_eval.collect("sketch")
    photo, gm = broadcast_eval.collect("photo")
    bias, bm = broadcast_bias_eval.collect("sketch")
    projected, am = affine_eval.collect("sketch")
    sketch = {
        **sketch,
        "B00": bias["B00"],
        "B11": bias["B11"],
        "plane": projected["plane"],
    }
    _, gl, src = io.labels()
    cls = gl[src]
    gl = gl.cuda()
    cls = cls.cuda()
    perm = gl.argsort(stable=True)
    cases = gain.GROUPS[role]
    gallery = "100" if role == "uniform" else "111"
    g = photo[gallery].cuda()
    keys = list(dict.fromkeys(k for case in cases for k in case[1:]))
    bank = {}
    src_score = []
    aps = []
    for key in keys:
        mat, ap, scores = ranks(sketch[key].cuda(), g, cls, gl, perm)
        bank[key] = (mat, ap)
        src_score.append(scores.gather(1, src[:, None])[:, 0].numpy())
        aps.append(ap.numpy())
        del scores
        print("ranked", key, round(ap.mean().item(), 7), flush=True)
    pairs = []
    bounds = []
    tested = []
    for name, i, j in cases:
        a, ap0 = bank[i]
        b, ap1 = bank[j]
        counts, cap, err = compute(a, b, ap0, ap1, cls, gl)
        pairs.append(counts)
        bounds.append(cap)
        tested.append(err)
        print("verified", name, flush=True)
    f = io.OUT / ("reversals-" + role + ".npz")
    np.savez_compressed(
        f,
        costs=np.array(pairs),
        conflict=np.array(bounds),
        checks=np.stack(tested),
        ap=np.stack(aps),
        source_score=np.stack(src_score),
        source_id=src.numpy(),
        query_index=np.arange(len(src)),
        class_id=cls.cpu().numpy(),
        photo_class=gl.cpu().numpy(),
    )
    files = [
        __file__,
        PLAN,
        io.__file__,
        audit.__file__,
        gain.__file__,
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
        "checked_tiles": [[16, 64], [8, 128]],
        "triton": triton.__version__,
        "coverage": io.COVERAGE,
        "checkpoint": io.visual.CHECKPOINT_SHA,
        "inputs": [qm, gm, bm, am],
        "order": cases,
        "keys": keys,
        "gallery": gallery,
        "sources": {Path(p).relative_to(io.ROOT).as_posix(): io.sha(p) for p in files},
        "sha256": io.sha(f),
    }
    f.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    print("ready", role, f.stat().st_size, flush=True)


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2])
