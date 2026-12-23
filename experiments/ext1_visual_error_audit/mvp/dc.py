"""Retain the selective energy fraction of the DC patch readout. Inference only."""

import json
import sys
from pathlib import Path

import torch
from torch.nn import functional as F

from experiments.ext1_visual_error_audit import capture as io
from experiments.ext1_visual_error_audit.mvp import freeze

BRANCH = "research/selective-dc-readout"
PROTOCOL = io.ROOT / "docs/results/ext1-visual-error-audit/dc-protocol.md"
NAMES = ("fixed", "centered", "common", "selective")


def kernels(att):
    a = att.double()
    a = a / a.sum(-1, keepdim=True)
    u = torch.full_like(a, 1 / a.size(-1))
    d = a - u
    g = d.square().sum(-1, keepdim=True) / a.square().sum(-1, keepdim=True)
    torch.testing.assert_close(
        g, 1 - 1 / (a.size(-1) * a.square().sum(-1, keepdim=True)), atol=1e-12, rtol=0
    )
    return torch.stack([a, d, d + g.mean(1, keepdim=True) * u, d + g * u], dim=2), g


def controls():
    unif = torch.ones(2, 12, 49, device="cuda", dtype=torch.double) / 49
    flat, g = kernels(unif)
    assert flat[:, :, 1:].abs().max() < 1e-14 and g.max() < 1e-20
    point = torch.zeros_like(unif)
    point[:, :, 0] = 1.0
    rd, g = kernels(point)
    torch.testing.assert_close(g, torch.full_like(g, 48 / 49), rtol=0, atol=1e-12)
    torch.testing.assert_close(rd[:, :, 2], rd[:, :, 3], rtol=0, atol=1e-12)


@torch.inference_mode()
def run(role, revision):
    io.setup()
    controls()
    values, old, op, info = freeze.cached(role)
    op = {k: v.double() for k, v in op.items()}
    blocks, gains = [], []
    fallback = torch.zeros(4, dtype=torch.long, device="cuda")
    largest = 0.0
    for i in range(0, len(values), 128):
        sl = slice(i, i + 128)
        att = old["attention"][sl].cuda()
        a, g = kernels(att)
        v = values[sl].cuda().double()
        projected = freeze.linear((a @ v).transpose(1, 2).flatten(2), op)
        if i == 0:
            solo, _ = kernels(att[:1])
            torch.testing.assert_close(solo, a[:1], atol=1e-12, rtol=0)
            # Same difference between any two spatial coefficients.
            x = a[:, :, 3] - a[:, :, 0]
            torch.testing.assert_close(
                x, x.mean(-1, keepdim=True).expand_as(x), atol=1e-12, rtol=0
            )
            torch.testing.assert_close(
                a[:, :, 3].sum(-1, keepdim=True), g, atol=1e-12, rtol=0
            )
            torch.testing.assert_close(
                a[:, :, 2].sum((1, 2)), a[:, :, 3].sum((1, 2)), atol=1e-12, rtol=0
            )
            native = (a[:, :, 0:1] @ v).squeeze(2)
            alt = freeze.linear((native - (1 - g) * v.mean(2)).flatten(1), op)
            torch.testing.assert_close(alt, projected[:, 3], atol=1e-10, rtol=1e-10)
        assert torch.isfinite(projected).all() and g.min() >= 0 and g.max() < 1
        norm = projected.norm(dim=2, keepdim=True)
        degenerate = norm < 1e-12
        fallback += degenerate.sum((0, 2))
        ref = old["visual"][sl]
        result = (
            torch.where(
                degenerate, ref[:, None].cuda().double(), F.normalize(projected, dim=2)
            )
            .float()
            .cpu()
        )
        largest = max(largest, float((result[:, 0] - ref).abs().max()))
        assert largest < 1e-5
        blocks.append(result)
        gains.append(g.squeeze(-1).cpu())
    out = torch.cat(blocks)
    gain = torch.cat(gains)
    path = io.META / ("dc-" + role + ".pt")
    desc = {name: out[:, j].contiguous() for j, name in enumerate(NAMES)}
    desc["fixed"] = old["visual"].contiguous()
    torch.save(desc, path)
    m = dict(
        source=io.sha(Path(__file__)),
        plan=io.sha(PROTOCOL),
        cache=info,
        role=role,
        base_commit=revision,
        worst=largest,
        sha256=io.sha(path),
        branch=BRANCH,
        n=len(values),
        reference=info["input"],
        fallback=fallback.cpu().tolist(),
        gain=float(gain.mean()),
        spread=float(gain.std(1, correction=0).mean()),
    )
    path.with_suffix(".json").write_text(json.dumps(m, indent=2))
    print("ready", role, len(values), largest, m["gain"], m["fallback"], flush=True)


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2])
