"""Diagnostics for observed flips. No score replacement or new retrieval rank."""

import json
import sys
from pathlib import Path

import numpy as np
import torch
import triton
import triton.language as tl

from experiments.ext1_visual_error_audit import audit, disjoint, flips, gain, individual
from experiments.ext1_visual_error_audit import capture as io
from experiments.ext1_visual_error_audit.mvp import (
    affine_eval,
    broadcast_bias_eval,
    broadcast_eval,
)

PLAN = io.ROOT / "docs/results/ext1-visual-error-audit/shift-size-protocol.md"
BRANCH = "research/query-shift-identification"


@triton.jit
def _test(
    X,
    Y,
    G,
    L,
    F,
    Edges,
    Out,
    own,
    start,
    p,
    GALLERY: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
):
    q = tl.program_id(0)
    k = tl.program_id(1)
    i = tl.program_id(2) * M + tl.arange(0, M)
    lo = tl.load(Edges + k)
    hi = tl.load(Edges + k + 1)
    j = lo + tl.arange(0, N)
    valid = j < hi
    cols = start + i
    xi = tl.load(X + q * GALLERY + cols, mask=i < p, other=0.0).to(tl.float64)
    yi = tl.load(Y + q * GALLERY + cols, mask=i < p, other=0.0).to(tl.float64)
    xj = tl.load(X + q * GALLERY + j, mask=valid, other=0.0).to(tl.float64)
    yj = tl.load(Y + q * GALLERY + j, mask=valid, other=0.0).to(tl.float64)
    a = xi[:, None] - xj[None, :]
    b = yi[:, None] - yj[None, :]
    pos = (a < 0.0) & (b > 0.0) & valid[None, :] & (k != own)
    neg = (a > 0.0) & (b < 0.0) & valid[None, :] & (k != own)
    gi = tl.load(G + k * GALLERY + cols, mask=i < p, other=0.0)
    gj = tl.load(G + k * GALLERY + j, mask=valid, other=0.0)
    f = tl.load(F + q)
    li = tl.load(L + f * GALLERY + cols, mask=i < p, other=0.0)
    lj = tl.load(L + f * GALLERY + j, mask=valid, other=0.0)
    d = gi[:, None] - gj[None, :]
    e = li[:, None] - lj[None, :]
    shared = tl.where(pos, d > (-a), d < (-a))
    group = tl.where(pos, e > (-a), e < (-a))
    tag = shared.to(tl.int32) + 2 * group.to(tl.int32)
    lane = ((q * p + i) * 25 + k) * 8
    for t in tl.static_range(4):
        tl.store(Out + lane + t, tl.sum((pos & (tag == t)).to(tl.int32), 1), mask=i < p)
        tl.store(
            Out + lane + 4 + t, tl.sum((neg & (tag == t)).to(tl.int32), 1), mask=i < p
        )


def kernel(x, y, g, l, fold, edges, c, p, start):
    h, n = x.shape
    out = torch.empty((h, p, 25, 2, 4), device="cuda", dtype=torch.int16)
    args = (x, y, g, l, fold, edges)
    assert all(a.is_contiguous() and a.is_cuda for a in args)
    assert (
        g.dtype == l.dtype == torch.float64 and fold.dtype == edges.dtype == torch.int32
    )
    assert (edges[1:] - edges[:-1]).max() <= 1024
    _test[(h, 25, triton.cdiv(p, 4))](*args, out, c, start, p, n, 4, 1024, num_warps=8)
    assert out.min() >= 0
    return out


def slow(x, y, g, l, f, edges, c, p, start):
    check = torch.zeros((p, 25, 2, 4), device="cuda", dtype=torch.int16)
    for k in range(25):
        if k == c:
            continue
        i = slice(start, start + p)
        j = slice(edges[k], edges[k + 1])
        old = x[i, None].double() - x[None, j].double()
        new = y[i, None].double() - y[None, j].double()
        global_move = g[k, i, None] - g[k, None, j]
        local_move = l[f, i, None] - l[f, None, j]
        for side, sign in enumerate((1, -1)):
            changed = (old * sign < 0) & (new * sign > 0)
            u = sign * global_move > old.abs()
            v = sign * local_move > old.abs()
            for t in range(4):
                use = changed & (u == bool(t & 1)) & (v == bool(t & 2))
                check[:, k, side, t] = use.sum(1)
    return check


def validate():
    dim = 25 * 11
    x, y = [torch.randint(0, 6, (3, dim), device="cuda").float() for _ in range(2)]
    g = torch.randint(-5, 6, (25, dim), device="cuda").double()
    l = torch.randint(-5, 6, (2, dim), device="cuda").double()
    f = torch.tensor([0, 1, 1], dtype=torch.int32, device="cuda")
    edges = torch.arange(26, dtype=torch.int32, device="cuda") * 11
    out = kernel(x, y, g, l, f, edges, 7, 11, 77)
    for j in range(3):
        check = slow(x[j], y[j], g, l, int(f[j]), edges.tolist(), 7, 11, 77)
        assert torch.equal(check, out[j])


def compute(a, b, cls, gl, src, fold):
    packed0, x = a
    packed1, y = b
    # Labels index the already recorded changes, never an input to the encoder.
    scale = 1 / (src.bincount()[src].double() * 50)
    means = []
    for k in range(50):
        ids = torch.where((fold * 25 + cls) == k)[0]
        assert (
            src[ids].unique().numel() == 50 and abs(scale[ids].sum().item() - 1) < 1e-10
        )
        means.append(
            scale[ids].cuda() @ (y[ids].cuda().double() - x[ids].cuda().double())
        )
    h = torch.stack(means).view(2, 25, -1)
    mean = h.mean(0)
    sizes = gl.bincount().tolist()
    edges = [0] + np.cumsum(sizes).tolist()
    d = torch.tensor(edges, device="cuda", dtype=torch.int32)
    pay = torch.zeros((25, 25, 2, 4), device="cuda", dtype=torch.double)
    counts = torch.zeros_like(pay, dtype=torch.long)
    for c, p in enumerate(sizes):
        ids = torch.where(cls == c)[0]
        start = edges[c]
        s = (mean.sum(0) - mean[c] - mean) / 23
        s[c] = 0
        l = h[:, c].flip(0).contiguous()
        f = fold[ids].int().cuda().contiguous()
        assert set(src[ids][f.cpu() == 0].tolist()).isdisjoint(
            src[ids][f.cpu() == 1].tolist()
        )
        for k in ((c + 1) % 25, (c + 12) % 25):
            keep = [j for j in range(25) if j not in (k, c)]
            torch.testing.assert_close(s[k], mean[keep].mean(0), rtol=0, atol=1e-12)
        r = x[ids].cuda().contiguous()
        t = y[ids].cuda().contiguous()
        out = kernel(r, t, s, l, f, d, c, p, start)
        if c in (0, 12, 24):
            assert torch.equal(
                out[0], slow(r[0], t[0], s, l, int(f[0]), edges, c, p, start)
            )
        for side, packed in enumerate((packed0, packed1)):
            vals = out[:, :, :, side, :]
            rank = packed[ids, start : start + p] >> 16
            unit = (rank.double() * p).reciprocal()
            for lo in range(0, len(ids), 64):
                sl = slice(lo, lo + 64)
                z = vals[sl]
                counts[c, :, side] += z.sum((0, 1))
                pay[c, :, side] += (
                    unit[sl, :].flatten() @ z.reshape(-1, 100).double()
                ).view(25, 4)
        if c % 5 == 0:
            print("class", c, flush=True)
        del out, vals, z
    return pay.cpu().numpy(), counts.cpu().numpy()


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
    split = disjoint.partition(src.numpy(), gl.numpy())
    ref, digest = individual.auxiliary("individual-sketch")
    np.testing.assert_array_equal(ref["fold"], split)
    fold = torch.tensor(split)[src]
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
        mat, ap, scores = flips.ranks(sketch[key].cuda(), g, cls, gl, perm)
        bank[key] = (
            mat,
            ((scores + 1) * 0.5)
            .clamp(min=torch.finfo(torch.float32).eps, max=1.0)[:, perm.cpu()]
            .contiguous(),
        )
        src_score.append(scores.gather(1, src[:, None])[:, 0].numpy())
        aps.append(ap.numpy())
        del scores
        print("ranked", key, round(ap.mean().item(), 7), flush=True)
    pairs = []
    tally = []
    for name, i, j in cases:
        summary, counts = compute(bank[i], bank[j], cls.cpu(), gl.cpu(), src, fold)
        pairs.append(summary)
        tally.append(counts)
        print("done", name, flush=True)
    f = io.OUT / ("shift-size-" + role + ".npz")
    np.savez_compressed(
        f,
        costs=np.array(pairs),
        counts=np.array(tally),
        fold=split,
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
        flips.__file__,
        individual.__file__,
        disjoint.__file__,
        io.__file__,
        audit.__file__,
        gain.__file__,
        broadcast_eval.__file__,
        broadcast_bias_eval.__file__,
        affine_eval.__file__,
    ]
    meta = {
        "branch": BRANCH,
        "base_commit": commit,
        "seen": 0,
        "seed": 42,
        "role": role,
        "split": "sketchy_1",
        "gpu": torch.cuda.get_device_name(),
        "individual": digest,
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
