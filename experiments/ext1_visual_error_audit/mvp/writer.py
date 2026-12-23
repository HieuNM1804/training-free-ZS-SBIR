"""Frozen visual Hopfield read on MLP write directions. No image bank, text or gradients."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits
from torch.nn import functional as F

from experiments.ext1_visual_error_audit import capture as io
from experiments.ext1_visual_error_audit.mvp import freeze

BRANCH = "research/writer-association"
PROTOCOL = io.ROOT / "docs/results/ext1-visual-error-audit/writer-protocol.md"
NAMES = ("fixed", "basic", "linear", "direct", "rotated", "writer")


def digest(x):
    return hashlib.sha256(x.contiguous().cpu().numpy().tobytes()).hexdigest()


def normalized(x):
    assert x.norm(dim=1).min() > 1e-12
    return F.normalize(x, dim=1)


def make_memory(reader):
    v = reader.visual
    early, last = reader.blocks[-2:]
    w = early.mlp.c_proj.weight.T.double()
    assert w.shape == (3072, 768)
    fc = last.attn
    wv = fc.in_proj_weight.chunk(3)[2].double()
    op = {
        "out": fc.out_proj.weight.double(),
        "gain": v.ln_post.weight.double(),
        "proj": v.proj.double(),
    }
    centered = w - w.mean(1, keepdim=True)
    lifted = centered * last.ln_1.weight.double()
    values = F.linear(lifted, wv)
    a = normalized(freeze.linear(values, op))
    direct = normalized((centered * op["gain"]) @ op["proj"])
    rng = np.random.default_rng(42)
    with threadpool_limits(limits=1, user_api="blas"):
        q, r = np.linalg.qr(rng.standard_normal((512, 512)))
    orth = torch.from_numpy(q * np.sign(np.diag(r))).to(a.device)
    rotated = a @ orth
    torch.testing.assert_close(
        orth.T @ orth,
        torch.eye(512, device=a.device, dtype=a.dtype),
        rtol=0,
        atol=1e-12,
    )
    torch.testing.assert_close(a @ a.T, rotated @ rotated.T, atol=1e-12, rtol=0)
    # Independent construction through the 49-value read, with nonuniform weights.
    sample = torch.arange(0, len(w), 257, device=w.device)
    table = values[sample].view(len(sample), 12, 1, 64).expand(-1, -1, 49, -1)
    probs = torch.randn(len(sample), 12, 49, dtype=w.dtype, device=w.device).softmax(-1)
    torch.testing.assert_close(
        normalized(freeze.pool(table, probs, op)), a[sample], atol=1e-12, rtol=0
    )
    return a, direct, rotated


def retrieve(x, bank):
    logits = x @ bank.T * bank.size(1) ** 0.5
    p = logits.softmax(1)
    return p @ bank, (p - 1 / len(bank)) @ bank, p


def responses(x, a, direct, rotated, validate):
    basic, out, prob = retrieve(x, a)
    centered = a - a.mean(0, keepdim=True)
    linear = (x @ centered.T) @ centered
    if validate:
        single = retrieve(x[:1], a)[1]
        torch.testing.assert_close(single, out[:1], atol=1e-12, rtol=0)
        null = retrieve(torch.zeros_like(x[:1]), a)[0]
        torch.testing.assert_close(basic - null, out, atol=1e-12, rtol=0)
        torch.testing.assert_close(
            linear[:2], x[:2] @ (centered.T @ centered), atol=1e-11, rtol=0
        )
        # Pure algebraic consistency for sign and indexing of the leading term.
        eps = 1e-5
        slope = (retrieve(x[:2] * eps, a)[1] - retrieve(-x[:2] * eps, a)[1]) / (2 * eps)
        torch.testing.assert_close(
            slope, linear[:2] * (512**0.5 / len(a)), atol=1e-10, rtol=0
        )
    vectors = torch.stack(
        (x, basic, linear, retrieve(x, direct)[1], retrieve(x, rotated)[1], out), 1
    )
    norm = vectors.norm(dim=2, keepdim=True)
    assert torch.isfinite(vectors).all()
    fallback = norm < 1e-12
    z = torch.where(fallback, x[:, None, :], F.normalize(vectors, dim=2))
    return z.float(), fallback.sum((0, 2)), 1 / prob.square().sum(1)


@torch.inference_mode()
def run(role, revision):
    io.setup()
    ck = next(
        Path("/kaggle/input/datasets/nguynminhhiuu/clipvit32").rglob("ViT-B-32.pt")
    )
    reader = io.visual.VisualReadouts(ck)
    memory = make_memory(reader)
    assert all(
        not p.requires_grad and p.grad is None for p in reader.visual.parameters()
    )
    old, info = freeze.source(role)
    x = old["visual"]
    out = []
    hits = []
    count = torch.zeros(len(NAMES), device="cuda", dtype=torch.int64)
    for i in range(0, len(x), 256):
        u = x[i : i + 256].cuda().double()
        z, fb, v = responses(u, *memory, i == 0)
        torch.testing.assert_close(
            z.norm(dim=2), torch.ones_like(z[:, :, 0]), atol=1e-5, rtol=0
        )
        torch.testing.assert_close(z[:, 0], u.float(), atol=1e-6, rtol=0)
        out.append(z.cpu())
        hits.append(v.cpu())
        count += fb
    features = torch.cat(out)
    eff = torch.cat(hits)
    path = io.META / ("writer-" + role + ".pt")
    data = {k: features[:, i].contiguous() for i, k in enumerate(NAMES)}
    data["fixed"] = x.contiguous()
    torch.save(data, path)
    m = {
        "role": role,
        "n": len(x),
        "reference": info["tensors"][role],
        "source": io.sha(Path(__file__)),
        "plan": io.sha(PROTOCOL),
        "branch": BRANCH,
        "base_commit": revision,
        "sha256": io.sha(path),
        "banks": [digest(v) for v in memory],
        "fallback": count.tolist(),
        "effective": float(eff.mean()),
        "shape": list(memory[0].shape),
        "seed": 42,
    }
    path.with_suffix(".json").write_text(json.dumps(m, indent=2))
    print("ready", role, len(x), m["effective"], m["fallback"], flush=True)


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2])
