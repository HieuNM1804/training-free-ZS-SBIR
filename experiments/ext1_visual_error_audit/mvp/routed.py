"""Per-image weight normalization of the frozen output coordinates, with a static control."""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.ext1_visual_error_audit import capture as io
from experiments.ext1_visual_error_audit.mvp import freeze, score

BRANCH = "research/routed-weight-norm"
PLAN = io.ROOT / "docs/results/ext1-visual-error-audit/routed-norm-protocol.md"


def scale(a, energy):
    return (a.square().sum(2) @ energy).sqrt()


def transform(z, a, energy):
    std = energy.sum(0).sqrt()
    std_cond = scale(a, energy)
    assert std_cond.min() > 0 and std.min() > 0
    x = F.normalize(z / std, dim=1)
    y = F.normalize(z / std_cond, dim=1)
    cv = (std_cond / std).std(1, unbiased=False) / (std_cond / std).mean(1)
    return x, y, cv


def check(v, a, z, B):
    energy = B.square().sum(1)
    mat = (a[0, :, :, None, None] * B[:, None, :, :]).reshape(-1, 512)
    projected = v[0].flatten() @ mat
    normalized = F.normalize(v[0].flatten() @ F.normalize(mat, dim=0), dim=0)
    torch.testing.assert_close(projected, z[0], atol=1e-10, rtol=1e-9)
    torch.testing.assert_close(
        mat.norm(dim=0), scale(a, energy)[0], atol=1e-10, rtol=1e-9
    )
    static, routed, _ = transform(z, a, energy)
    torch.testing.assert_close(normalized, routed[0], atol=1e-10, rtol=1e-9)
    shared = a[:, 0:1].expand_as(a)
    flat_x, flat_y, _ = transform(z, shared, energy)
    torch.testing.assert_close(flat_x, flat_y, atol=1e-10, rtol=1e-9)
    factor = torch.linspace(0.1, 2.0, 512, device="cuda", dtype=torch.double)
    alt_static, alt, _ = transform(z * factor, a, (B * factor).square().sum(1))
    torch.testing.assert_close(static, alt_static, atol=1e-10, rtol=1e-9)
    torch.testing.assert_close(routed, alt, atol=1e-10, rtol=1e-9)
    return float((normalized - routed[0]).abs().max())


def features(role):
    values, old, op, meta = freeze.cached(role)
    op = {k: t.double() for k, t in op.items()}
    b = freeze.linear(torch.eye(768, dtype=torch.double, device="cuda"), op).reshape(
        12, 64, 512
    )
    energy = b.square().sum(1)
    fixed = old["visual"].cuda()
    x, y, diag = [], [], []
    for i in range(0, len(fixed), 128):
        sl = slice(i, i + 128)
        v = values[sl].cuda().double()
        a = old["attention"][sl].cuda().double()
        z = freeze.pool(v, a, op)
        torch.testing.assert_close(
            F.normalize(z, dim=1), fixed[sl].double(), atol=1e-6, rtol=0
        )
        u, r, cv = transform(z, a, energy)
        if i == 0:
            err = check(v, a, z, b)
            alone = transform(freeze.pool(v[:1], a[:1], op), a[:1], energy)[1]
            torch.testing.assert_close(alone[0], r[0], atol=1e-10, rtol=1e-9)
        x.append(u.float())
        y.append(r.float())
        diag.append(
            torch.column_stack(
                [cv, (r * u).sum(1), (u * fixed[sl]).sum(1), (r * fixed[sl]).sum(1)]
            )
        )
    output = {"fixed": fixed, "static": torch.cat(x), "routed": torch.cat(y)}
    for a in output.values():
        torch.testing.assert_close(
            a.norm(dim=1), torch.ones_like(a[:, 0]), atol=1e-5, rtol=0
        )
    summary = {
        "reference": meta["input"],
        "role": role,
        "cache": meta,
        "err": err,
        "n": len(fixed),
    }
    return output, torch.cat(diag).cpu().numpy(), summary


@torch.inference_mode()
def run(group, commit):
    io.setup()
    sketches, ds, qm = features("sketch")
    photos, dp, gm = features("photo")
    _, gl, src = io.labels()
    cls = gl[src]
    assert len(src) == 14179 and len(gl) == 17100 and group in ("base", "transfer")
    data = {"sketch_info": ds, "photo_info": dp}
    cases = {
        "base": [("fixed", "fixed", "fixed"), ("static", "static", "static")],
        "transfer": [
            ("routed", "routed", "routed"),
            ("sketch", "routed", "fixed"),
            ("photo", "fixed", "routed"),
        ],
    }
    for key, first, second in cases[group]:
        q, g = sketches[first].cuda(), photos[second].cuda()
        rows = []
        for lo in range(0, len(q), 64):
            sl = slice(lo, lo + 64)
            sim = q[sl] @ g.T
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
    f = io.OUT / ("routed-" + group + ".npz")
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
        "columns": ["ap", "p100", "ahead", "tie", "cosine"],
        "pairs": cases[group],
        "inputs": [qm, gm],
        "stats": ["cv", "static_routed", "fixed_static", "fixed_routed"],
        "sources": {Path(x).relative_to(io.ROOT).as_posix(): io.sha(x) for x in files},
        "checkpoint": io.visual.CHECKPOINT_SHA,
        "coverage": io.COVERAGE,
    }
    f.with_suffix(".json").write_text(json.dumps(log, indent=2))
    print("ready", group, f.stat().st_size, flush=True)


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2])
