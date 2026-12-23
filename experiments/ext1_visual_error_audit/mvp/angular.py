"""Mean direction of independent categorical reads from the original 12 x 49 visual head table."""

import hashlib
import json
import sys
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from experiments.ext1_visual_error_audit import capture as io
from experiments.ext1_visual_error_audit.mvp import freeze

BRANCH = "research/angular-categorical-read"
PROTOCOL = io.ROOT / "docs/results/ext1-visual-error-audit/angular-protocol.md"
NAMES = ("fixed", "linear", "half", "angular")
POINTS = 4096


def transform(v, a, projection, sobol):
    n, h, k, d = v.shape
    assert (h, k, d) == (12, 49, 64)
    cumulative = a.double().cumsum(-1)
    cdf = cumulative / cumulative[:, :, -1:]
    u = sobol[None].expand(n, -1, -1).contiguous()
    loc = torch.searchsorted(cdf.contiguous(), u, right=True)
    # [image, head, quadrature node, channel]
    selected = torch.gather(v, 2, loc[..., None].expand(-1, -1, -1, d))
    z = selected.transpose(1, 2).reshape(n, -1, h * d) @ projection
    length = z.norm(dim=-1, keepdim=True)
    dirs = z / length.clamp_min(1e-12)
    unit = dirs.mean(1)
    half = dirs[:, : sobol.size(1) // 2].mean(1)
    raw = z.mean(1)
    return (
        torch.stack([raw, half, unit], dim=1),
        (length < 1e-12).sum(),
        unit.norm(dim=1),
    )


def check(v, a, op, projection, nodes):
    point = torch.zeros_like(a[:1])
    point[:, :, 0] = 1.0
    both = point.clone()
    both[:, 0, :2] = 0.5
    fixed = freeze.pool(v[:1], point, op)
    y = point.clone()
    y[:, 0, 0] = 0.0
    y[:, 0, 1] = 1.0
    alt = freeze.pool(v[:1], y, op)
    for prob, x1, x2 in ((point, fixed, fixed), (both, fixed, alt)):
        # In this dyadic example every complete half has the exact same two masses.
        val, z, _ = transform(v[:1], prob, projection, nodes)
        assert z == 0
        mean = (x1 + x2) / 2
        direction = (F.normalize(x1, dim=1) + F.normalize(x2, dim=1)) / 2
        torch.testing.assert_close(val[:, 0], mean, atol=2e-5, rtol=2e-5)
        torch.testing.assert_close(val[:, 1], direction, atol=2e-6, rtol=2e-5)
        torch.testing.assert_close(val[:, 2], direction, atol=2e-6, rtol=2e-5)


@torch.inference_mode()
def run(role, commit):
    io.setup()
    values, old, op, cache = freeze.cached(role)
    projection = freeze.linear(torch.eye(768, device="cuda"), op)
    seq = torch.quasirandom.SobolEngine(12, scramble=True, seed=42).draw_base2(
        12, dtype=torch.double
    )
    assert seq.shape == (POINTS, 12) and seq.min() >= 0 and seq.max() < 1
    code = hashlib.sha256(seq.numpy().tobytes()).hexdigest()
    nodes = seq.T.contiguous().cuda()
    out = []
    stats = []
    counts = torch.zeros(4, dtype=torch.long, device="cuda")
    worst = 0.0
    start = time.perf_counter()
    for i in range(0, len(values), 24):
        sl = slice(i, i + 24)
        v, a = values[sl].cuda(), old["attention"][sl].cuda()
        true = old["visual"][sl].cuda()
        expected = F.normalize(freeze.pool(v, a, op), dim=1)
        worst = max(worst, float((expected - true).abs().max()))
        assert worst < 2e-6
        if i == 0:
            check(v, a, op, projection, nodes)
        result, z, agreement = transform(v, a, projection, nodes)
        if i == 0:
            solo, _, _ = transform(v[:1], a[:1], projection, nodes)
            torch.testing.assert_close(solo, result[:1], atol=2e-5, rtol=2e-5)
        assert torch.isfinite(result).all()
        bad = result.norm(dim=2) < 1e-12
        counts[0] += z
        counts[1:] += bad.sum(0)
        vec = torch.where(bad[:, :, None], true[:, None, :], F.normalize(result, dim=2))
        torch.testing.assert_close(
            vec.norm(dim=2), torch.ones_like(vec[:, :, 0]), atol=1e-5, rtol=0
        )
        out.append(vec.cpu())
        stats.append(
            torch.column_stack(
                (
                    agreement,
                    (vec[:, 0] * true).sum(1),
                    (vec[:, 1] * vec[:, 2]).sum(1),
                    (vec[:, 2] * true).sum(1),
                )
            ).cpu()
        )
        if i % 3072 == 0:
            print(role, i, round(time.perf_counter() - start, 2), worst, flush=True)
    feats = torch.cat(out)
    diag = torch.cat(stats)
    f = io.META / ("angular-" + role + ".pt")
    data = {k: feats[:, j].contiguous() for j, k in enumerate(NAMES[1:])}
    data["fixed"] = old["visual"].contiguous()
    torch.save(data, f)
    m = {
        "source": io.sha(Path(__file__)),
        "plan": io.sha(PROTOCOL),
        "cache": cache,
        "reference": cache["input"],
        "base_commit": commit,
        "branch": BRANCH,
        "role": role,
        "seed": 42,
        "nodes": code,
        "count": POINTS,
        "n": len(feats),
        "worst": worst,
        "sha256": io.sha(f),
        "fallback": counts.tolist(),
        "elapsed": time.perf_counter() - start,
        "metrics": [
            "mean_resultant_length",
            "fixed_linear",
            "half_angular",
            "fixed_angular",
        ],
        "mean": diag.double().mean(0).tolist(),
        "minimum": diag.min(0).values.tolist(),
    }
    f.with_suffix(".json").write_text(json.dumps(m, indent=2))
    print("ready", role, len(feats), m["mean"], m["fallback"], flush=True)


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2])
