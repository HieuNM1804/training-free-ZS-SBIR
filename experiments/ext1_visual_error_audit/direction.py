"""Separate a change in the single direction from a PSD residual orthogonal to it."""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.ext1_visual_error_audit import capture as io
from experiments.ext1_visual_error_audit import support
from experiments.ext1_visual_error_audit.mvp import bilinear, freeze, score

BRANCH = "research/paired-direction-audit"
PLAN = io.ROOT / "docs/results/ext1-visual-error-audit/direction-protocol.md"
PAIRS = {"ends": ("global", "sketch"), "parts": ("direction", "orthogonal")}


def breakdown(m, u, g, norm, check):
    # u is the frozen, externally evaluated embedding, with its original rounding.
    s = u @ g.T
    c = (m.flatten(0, 1) @ g.T).reshape(len(u), 49, len(g))
    q = c.square().sum(1)
    message = m.double()
    self_read = (message @ u.double()[:, :, None]).squeeze(-1)
    a = self_read.square().sum(1, keepdim=True)
    p = F.normalize(self_read, dim=1)
    b = (p[:, None, :] @ message).squeeze(1)
    vec = F.normalize(b, dim=1)
    z = (b @ g.double().T).square()
    original = a * s.double().square()
    remainder = c.double().square().sum(1) - z
    assert a.min() > 0 and remainder.min() > -1e-6
    if check:
        residual = message - b[:, None, :] * p[:, :, None]
        torch.testing.assert_close(
            (residual @ u.double()[:, :, None]),
            torch.zeros_like(p[:, :, None]),
            atol=1e-10,
            rtol=0,
        )
        direct = (residual[:4] @ g[:48].double().T).square().sum(1)
        torch.testing.assert_close(direct, remainder[:4, :48], atol=1e-6, rtol=1e-6)
        cov = message[:4].transpose(1, 2) @ message[:4]
        explicit = cov - b[:4, :, None] * b[:4, None, :]
        torch.testing.assert_close(
            explicit,
            residual[:4].transpose(1, 2) @ residual[:4],
            atol=1e-10,
            rtol=1e-10,
        )
        torch.testing.assert_close(
            b[:4],
            (cov @ u[:4].double()[:, :, None]).squeeze(-1) / a[:4].sqrt(),
            atol=1e-10,
            rtol=1e-10,
        )
        torch.testing.assert_close(
            (b[:4] * u[:4]).sum(1), a[:4, 0].sqrt(), atol=1e-6, rtol=1e-6
        )
    self_stats = support.evidence(self_read[:, :, None]).squeeze(1)
    stats = torch.column_stack(
        [
            self_stats,
            a,
            b.square().sum(1),
            message.square().sum((1, 2)),
            (vec * u).sum(1),
        ]
    )
    out = {
        "global": s.square(),
        "sketch": q / norm[:, None],
        "direction": (vec.float() @ g.T).square(),
        "orthogonal": ((original + remainder) / norm[:, None]).float(),
    }
    return out, stats, s, torch.stack((original, z - original, remainder), 2)


def compare(s, partition, same):
    # Reuse the exact same conditional controls and signed interpolation as the original report.
    row, idx, gap, cues = support.brackets(s, partition[:, :, 1:], same)
    valid = gap <= support.GAPS[0]
    r = row[valid]
    n = r.bincount(minlength=len(s))
    assert n.min() > 0 and (same[r, idx[valid]]).all()
    x = cues[valid]
    delta = torch.stack([x[:, 2] - x[:, 3], x[:, 7] - x[:, 8]], dim=1)
    row2, idx2, gap2, extra = support.brackets(
        s, torch.stack([partition[:, :, 0], partition.sum(2)], dim=2), same
    )
    for x1, x2 in ((row2, row), (idx2, idx), (gap2, gap)):
        assert torch.equal(x1, x2)
    e = extra[valid]
    allv = torch.column_stack([e[:, 2] - e[:, 3], delta, e[:, 7] - e[:, 8]])
    torch.testing.assert_close(allv[:, :3].sum(1), allv[:, 3], atol=1e-11, rtol=0)
    return torch.column_stack(
        [n, allv.new_zeros((len(s), 4)).index_add_(0, r, allv) / n[:, None]]
    )


@torch.inference_mode()
def run(group, commit):
    io.setup()
    assert group in PAIRS
    mat, q, qm = bilinear.messages("sketch")
    gf, meta = freeze.source("photo")
    g = gf["visual"].cuda()
    norms = bilinear.norm(mat)
    _, gl, src = io.labels()
    cls = gl[src]
    seen = []
    compare_rows = []
    rows = {key: [] for key in PAIRS[group]}
    for lo in range(0, len(q), 64):
        sl = slice(lo, lo + 64)
        scores, stats, s, parts = breakdown(
            mat[sl], q[sl], g, norms[sl], lo % 2048 == 0
        )
        seen.append(stats.cpu())
        if group == "ends":
            compare_rows.append(
                compare(s, parts, cls[sl, None].cuda() == gl[None, :].cuda()).cpu()
            )
        for key in PAIRS[group]:
            sim = scores[key]
            assert sim.min() >= -1e-6 and sim.max() <= 1.0001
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
            rows[key].append(
                torch.column_stack((m, ahead.cpu(), tie.cpu(), tgt[:, 0].cpu()))
            )
        if lo % 4096 == 0:
            print(group, lo, flush=True)
    data = {k: torch.cat(v).numpy() for k, v in rows.items()}
    if group == "ends":
        data["matched"] = torch.cat(compare_rows).numpy()
    f = io.OUT / ("direction-" + group + ".npz")
    np.savez_compressed(
        f,
        **data,
        sketch_only=torch.cat(seen).numpy(),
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
        score.metrics.__file__,
        score.evaluate.__file__,
        io.fixed.__file__,
        io.visual.__file__,
        bilinear.__file__,
        support.__file__,
    ]
    m = {
        "branch": BRANCH,
        "base_commit": commit,
        "split": "sketchy_1",
        "seed": 42,
        "seen": 0,
        "gpu": torch.cuda.get_device_name(),
        "inputs": meta["tensors"],
        "cache": qm,
        "coverage": io.COVERAGE,
        "sha256": io.sha(f),
        "checkpoint": io.visual.CHECKPOINT_SHA,
        "columns": ["ap", "p100", "ahead", "tie", "source_score"],
        "self": ["support", "negative", "a", "rank_one_trace", "trace", "cosine"],
        "matched": ["count", "original", "change", "remainder", "total"],
        "group": group,
        "sources": {Path(p).relative_to(io.ROOT).as_posix(): io.sha(p) for p in files},
    }
    f.with_suffix(".json").write_text(json.dumps(m, indent=2))
    print("ready", group, f.stat().st_size, flush=True)


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2])
