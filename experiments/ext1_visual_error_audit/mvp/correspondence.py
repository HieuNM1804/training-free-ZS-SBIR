"""Standardize attention/value correspondence by its exact finite-population variance."""

import itertools
import json
import sys
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from experiments.ext1_visual_error_audit import capture as io
from experiments.ext1_visual_error_audit.mvp import freeze

BRANCH = "research/patch-correspondence-null"
PLAN = io.ROOT / "docs/results/ext1-visual-error-audit/correspondence-protocol.md"
NAMES = ("center", "ncc", "separate", "shared")


def moments(a, v):
    # v is a table of messages in output space. Float64 preserves cancellation across heads.
    a = a - a.mean(2, keepdim=True)
    x = v - v.mean(2, keepdim=True)
    n = a.shape[2]
    k = a @ a.transpose(1, 2)
    numerator = (a[:, :, :, None] * x).sum((1, 2))
    energy = x.square().sum(2)
    scale = a.square().sum((1, 2))[:, None] * energy.sum(1)
    separate = (a.square().sum(2)[:, :, None] * energy).sum(1) / (n - 1)
    y = (k @ x.flatten(2)).view_as(x)
    shared = (y * x).sum((1, 2)) / (n - 1)
    assert (shared >= -1e-12).all()
    return numerator, torch.stack([scale, separate, shared.clamp_min(0)], dim=1)


def descriptors(a, v):
    z, variances = moments(a, v)
    den = variances.sqrt()
    ratio = z[:, None, :] / torch.where(den > 0, den, torch.ones_like(den))
    ratio = torch.where(den > 0, ratio, torch.zeros_like(ratio))
    vectors = torch.cat([z[:, None, :], ratio], dim=1)
    assert torch.isfinite(vectors).all() and vectors.norm(dim=2).min() > 0
    return F.normalize(vectors, dim=2), den.eq(0).sum((0, 2))


def check():
    generator = torch.Generator().manual_seed(42)
    a = torch.randn(3, 4, 5, generator=generator, dtype=torch.double).softmax(2)
    v = torch.randn(3, 4, 5, 9, generator=generator, dtype=torch.double)
    v[:, :, :, 0] = 1.0
    observed, var = moments(a, v)
    all_orders = list(itertools.permutations(range(5)))
    c = a - a.mean(2, keepdim=True)
    vals = torch.stack(
        [(c[:, :, :, None] * v[:, :, list(order)]).sum((1, 2)) for order in all_orders]
    )
    torch.testing.assert_close(
        vals.mean(0), torch.zeros_like(observed), rtol=0, atol=1e-12
    )
    torch.testing.assert_close(vals[0], observed, rtol=0, atol=1e-12)
    direct = vals.var(0, unbiased=False)
    torch.testing.assert_close(direct, var[:, 2], rtol=1e-10, atol=1e-12)
    ref, z = descriptors(a, v)
    assert torch.all(z == 3)
    order = [1, 3, 2, 4, 0]
    joint, _ = descriptors(a[:, :, order], v[:, :, order])
    torch.testing.assert_close(joint, ref, rtol=1e-10, atol=1e-12)
    factor = torch.arange(1, 10, dtype=torch.double)
    changed, _ = descriptors(a, v * factor)
    torch.testing.assert_close(changed[:, 1:], ref[:, 1:], rtol=1e-10, atol=1e-12)
    alone, _ = descriptors(a[:1], v[:1])
    torch.testing.assert_close(alone[0], ref[0], rtol=1e-10, atol=1e-12)
    return float((var[:, 2] - direct).abs().max())


@torch.inference_mode()
def run(role, commit):
    io.setup()
    err = check()
    torch.cuda.reset_peak_memory_stats()
    values, old, op, cache = freeze.cached(role)
    op = {k: t.double() for k, t in op.items()}
    b = freeze.linear(torch.eye(768, device="cuda", dtype=torch.double), op).reshape(
        12, 64, 512
    )
    pieces = []
    changes = []
    zeros = torch.zeros(3, dtype=torch.long, device="cuda")
    worst = 0.0
    start = time.perf_counter()
    for lo in range(0, len(values), 32):
        sl = slice(lo, lo + 32)
        v = values[sl].cuda().double()
        a = old["attention"][sl].cuda().double()
        original = old["visual"][sl].cuda().double()
        table = v @ b
        z = (a[:, :, :, None] * table).sum((1, 2))
        torch.testing.assert_close(z, freeze.pool(v, a, op), atol=1e-9, rtol=1e-10)
        worst = max(worst, float((F.normalize(z, dim=1) - original).abs().max()))
        assert worst < 2e-6
        descriptor, bad = descriptors(a, table)
        center = freeze.pool(v, a - a.mean(2, keepdim=True), op)
        torch.testing.assert_close(
            F.normalize(center, dim=1), descriptor[:, 0], atol=1e-9, rtol=1e-10
        )
        if lo == 0:
            solo, _ = descriptors(a[:1], table[:1])
            torch.testing.assert_close(solo[0], descriptor[0], rtol=1e-9, atol=1e-10)
        zeros += bad
        pieces.append(descriptor.float().cpu())
        changes.append(
            torch.column_stack(
                [
                    (descriptor[:, 3] * original).sum(1),
                    (descriptor[:, 3, None] * descriptor[:, :3]).sum(2),
                ]
            ).cpu()
        )
        if lo % 2048 == 0:
            print(role, lo, round(time.perf_counter() - start, 2), flush=True)
    output = torch.cat(pieces)
    data = {name: output[:, j].contiguous() for j, name in enumerate(NAMES)}
    data["fixed"] = old["visual"].contiguous()
    f = io.META / ("correspondence-" + role + ".pt")
    torch.save(data, f)
    log = {
        "branch": BRANCH,
        "base_commit": commit,
        "role": role,
        "seed": 42,
        "n": len(output),
        "source": io.sha(Path(__file__)),
        "plan": io.sha(PLAN),
        "cache": cache,
        "reference": cache["input"],
        "sha256": io.sha(f),
        "names": list(NAMES),
        "numerical_error": err,
        "worst": worst,
        "zero_variance": zeros.tolist(),
        "cosines": torch.cat(changes).mean(0).tolist(),
        "seconds": time.perf_counter() - start,
        "peak_mib": torch.cuda.max_memory_allocated() / 2**20,
    }
    f.with_suffix(".json").write_text(json.dumps(log, indent=2))
    print("ready", role, log["cosines"], log["zero_variance"], flush=True)


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2])
