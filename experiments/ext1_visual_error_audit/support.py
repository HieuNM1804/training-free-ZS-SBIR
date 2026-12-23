"""Conditional patch evidence for a fixed sketch or fixed photo, with no score edits."""

import json
import sys
from pathlib import Path

import numpy as np
import torch

from experiments.ext1_visual_error_audit import capture as io
from experiments.ext1_visual_error_audit.mvp import freeze

PLAN = io.ROOT / "docs/results/ext1-visual-error-audit/support-protocol.md"
BRANCH = "research/score-matched-patch-support"
GAPS = (1e-3, 1e-4, 2.0)
COLUMNS = [
    "matched",
    "sources",
    "error",
    "distance",
    "support",
    "support_control",
    "support_win",
    "support_lo",
    "support_hi",
    "opposition",
    "opposition_control",
    "opposition_win",
    "opposition_lo",
    "opposition_hi",
]


def evidence(c):
    pos = c.clamp_min(0)
    sq = pos.square().sum(1)
    support = pos.sum(1).square() / sq.clamp_min(1e-30)
    opposition = (-c).clamp_min(0).sum(1)
    return torch.stack([support, opposition], dim=2)


def brackets(s, metric, same):
    # Sort every row without dropping duplicates. Labels enter only here.
    vals, order = torch.sort(s, dim=1, stable=True)
    yes = same.gather(1, order)
    axis = torch.arange(s.shape[1], device=s.device)[None, :]
    below = torch.where(yes, -1, axis).cummax(1).values
    above = torch.where(yes, s.shape[1], axis).flip(1).cummin(1).values.flip(1)
    row, j = torch.where(yes & (below >= 0) & (above < s.shape[1]))
    l, r = below[row, j], above[row, j]
    si = vals[row, j].double()
    sl, sr = vals[row, l].double(), vals[row, r].double()
    t = torch.where(sr > sl, (si - sl) / (sr - sl).clamp_min(1e-30), 0.5)
    err = (si - ((1 - t) * sl + t * sr)).abs()
    gap = torch.maximum(si - sl, sr - si)
    idx = order[row, j]
    a = metric[row, idx].double()
    x = metric[row, order[row, l]].double()
    y = metric[row, order[row, r]].double()
    ctrl = x + (y - x) * t[:, None]
    sign = s.new_tensor([1.0, -1.0])
    win_l = ((a - x).sign() * sign + 1.0) / 2
    win_r = ((a - y).sign() * sign + 1.0) / 2
    win = (win_l + win_r) / 2
    columns = torch.stack([a, ctrl, win, win_l, win_r], dim=-1).flatten(1)
    return row, idx, gap, torch.cat([err[:, None], gap[:, None], columns], dim=1)


def summarize(s, metric, same, source, total):
    row, idx, gap, entries = brackets(s, metric, same)
    out = []
    for border in GAPS:
        ok = gap <= border
        rr = row[ok]
        ids = source[idx[ok]]
        unique, inverse, sizes = torch.unique(
            rr * total + ids, return_inverse=True, return_counts=True
        )
        n = rr.bincount(minlength=len(s))
        m = (unique // total).bincount(minlength=len(s))
        base = entries[ok]

        def collect(x, index=rr):
            table = x.new_zeros((len(s), x.shape[1]))
            return table.index_add_(0, index, x)

        # Every matched partner has the same weight. The control instead
        # gives all matched drawings from one source a total weight of one.
        raw = collect(base) / n.clamp_min(1)[:, None]
        balanced = collect(base / sizes[inverse, None]) / m.clamp_min(1)[:, None]
        out.append(
            torch.cat([n[:, None].double(), m[:, None].double(), raw, balanced], dim=1)
        )
    return torch.stack(out, dim=1)


def direct_check(s, metric, same, source, total):
    # The slower loop is independent of the vectorized neighbor calculation.
    result = summarize(s[:1], metric[:1], same[:1], source, total)[0].cpu().numpy()
    sv = s[0].cpu().numpy().astype(float)
    a = metric[0].cpu().numpy().astype(float)
    pos = same[0].cpu().numpy()
    labels = source.cpu().numpy()
    order = np.argsort(sv, kind="stable")
    neg = np.flatnonzero(~pos[order])
    for i, limit in enumerate(GAPS):
        stats = []
        ids = []
        for k in np.flatnonzero(pos[order]):
            p = neg.searchsorted(k)
            if p == 0 or p == len(neg):
                continue
            l, j, r = order[[neg[p - 1], k, neg[p]]]
            gap = max(sv[j] - sv[l], sv[r] - sv[j])
            if gap > limit:
                continue
            t = (sv[j] - sv[l]) / (sv[r] - sv[l]) if sv[r] > sv[l] else 0.5
            raw = [0.0, gap]
            for h, d in ((0, 1), (1, -1)):
                x = a[j, h]
                ctrl = (1 - t) * a[l, h] + t * a[r, h]
                lo, hi = (1 + np.sign(d * (x - a[[l, r], h]))) / 2
                raw.extend([x, ctrl, (lo + hi) / 2, lo, hi])
            stats.append(raw)
            ids.append(labels[j])
        if stats:
            unique, counts = np.unique(ids, return_counts=True)
            ww = 1 / counts[unique.searchsorted(ids)]
            want = np.r_[
                len(ids),
                len(unique),
                np.mean(stats, axis=0),
                np.average(stats, axis=0, weights=ww),
            ]
            np.testing.assert_allclose(result[i], want, rtol=0, atol=1e-9)
        else:
            assert not result[i].any()


@torch.inference_mode()
def run(role, commit):
    io.setup()
    assert role in ("sketch", "photo")
    other = "photo" if role == "sketch" else "sketch"
    v, old, op, meta = freeze.cached(role)
    opp, zm = freeze.source(other)
    assert zm["tensors"][role] == meta["input"]
    _, gl, src = io.labels()
    cls = gl[src]
    fixed, targets = (cls, gl) if role == "sketch" else (gl, cls)
    ids = torch.arange(len(gl)) if role == "sketch" else src
    ids, targets, fixed = ids.cuda(), targets.cuda(), fixed.cuda()
    x = old["visual"].cuda()
    y = opp["visual"].cuda()
    assert len(x) == len(fixed) and len(y) == len(targets)
    op = {k: t.double() for k, t in op.items()}
    rows = []
    peak = torch.zeros((), device="cuda")
    for i in range(0, len(x), 64):
        sl = slice(i, i + 64)
        a = old["attention"][sl].cuda().double()
        val = v[sl].cuda().double()
        local = (a[..., None] * val).transpose(1, 2).reshape(len(a), 49, 768)
        msg = freeze.linear(local, op)
        unit = msg / msg.sum(1).norm(dim=1, keepdim=True)[:, None, :]
        c = (unit.float().flatten(0, 1) @ y.T).reshape(len(a), 49, len(y))
        s = x[sl] @ y.T
        peak = torch.maximum(peak, (c.sum(1) - s).abs().max())
        metric = evidence(c)
        same = fixed[sl, None] == targets[None, :]
        if i == 0:
            torch.testing.assert_close(
                msg.sum(1), freeze.pool(val, a, op), atol=1e-10, rtol=1e-9
            )
            direct_check(s, metric, same, ids, len(gl))
            toy = torch.tensor([[[0.0, 1.0, -1.0], [0.0, 1.0, -2.0]]], device="cuda")
            torch.testing.assert_close(
                evidence(toy),
                torch.tensor([[[0.0, 0.0], [2.0, 0.0], [0.0, 3.0]]], device="cuda"),
            )
        arr = summarize(s, metric, same, ids, len(gl))
        rows.append(arr.cpu())
        if i % 3200 == 0:
            print(role, i, float(peak), flush=True)
    assert float(peak) < 2e-6
    z = torch.cat(rows)
    assert torch.isfinite(z).all() and z.shape == (len(x), 3, 2 * len(COLUMNS) - 2)
    f = io.OUT / ("support-" + role + ".npz")
    np.savez_compressed(
        f,
        table=z.float().numpy(),
        class_id=cls.numpy(),
        source_id=src.numpy(),
        photo_class=gl.numpy(),
    )
    sources = [__file__, PLAN, io.__file__, freeze.__file__, io.fixed.__file__]
    manifest = {
        "split": "sketchy_1",
        "seed": 42,
        "role": role,
        "seen": 0,
        "branch": BRANCH,
        "base_commit": commit,
        "sha256": io.sha(f),
        "inputs": zm["tensors"],
        "cache": meta,
        "checkpoint": io.visual.CHECKPOINT_SHA,
        "gpu": torch.cuda.get_device_name(),
        "coverage": io.COVERAGE,
        "sources": {
            Path(p).relative_to(io.ROOT).as_posix(): io.sha(p) for p in sources
        },
        "borders": GAPS,
        "columns": COLUMNS + ["balanced_" + k for k in COLUMNS[2:]],
        "peak": float(peak),
    }
    f.with_suffix(".json").write_text(json.dumps(manifest, indent=2))
    print("ready", role, f.stat().st_size, float(peak), flush=True)


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2])
