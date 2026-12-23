"""Trace only the uniform term of the original read through the frozen residual stream."""

import json
import sys
from pathlib import Path

import torch
from torch.nn import functional as F

from experiments.ext1_visual_error_audit import capture as io
from experiments.ext1_visual_error_audit import readout_parts as readout
from experiments.ext1_visual_error_audit.mvp import freeze

BRANCH = "research/uniform-write-origins"
PLAN = io.ROOT / "docs/results/ext1-visual-error-audit/origins-protocol.md"
NAMES = (
    ["rgb", "within", "position", "constant"]
    + [p + str(i) for i in range(1, 12) for p in ("attention", "mlp")]
    + ["beta"]
)


def origin(layer):
    att = layer.attn
    wv = att.in_proj_weight.chunk(3)[2]
    bv = att.in_proj_bias.chunk(3)[2]
    a = att.out_proj(F.linear(layer.ln_1.bias, wv, bv))
    m = layer.mlp(layer.ln_2.bias)
    return a.double(), m.double()


def apply_gain(layer, vector):
    return (vector - vector.mean(-1, keepdim=True)) * layer.weight.double()


def separate(reader, pixels, attn, offsets, check):
    v = reader.visual
    last = reader.blocks[-1]
    # The encoder input is always the original normalized image.
    raw = v.conv1(pixels).flatten(2).transpose(1, 2)
    z0 = (
        torch.cat((v.class_embedding.expand(len(raw), 1, -1), raw), 1)
        + v.positional_embedding
    )
    z = v.ln_pre(z0).transpose(0, 1)
    assert (
        v.conv1.bias is None
        and v.conv1.stride == (32, 32)
        and raw.shape[1:] == (49, 768)
    )
    dc = F.avg_pool2d(pixels.double(), 32).flatten(2).transpose(1, 2)
    rgb = F.linear(dc, v.conv1.weight.double().sum((2, 3)))
    pos = v.positional_embedding[1:].double().expand_as(rgb)
    initial = torch.rsqrt(
        z0[:, 1:].double().var(2, correction=0, keepdim=True) + v.ln_pre.eps
    )
    signals = []
    for block in reader.blocks[:-1]:
        a = block.attention(block.ln_1(z))
        z = z + a
        m = block.mlp(block.ln_2(z))
        z = z + m
        signals.extend([a[1:].transpose(0, 1), m[1:].transpose(0, 1)])
    x = z[1:].transpose(0, 1)
    ln = last.ln_1
    factor = torch.rsqrt(x.double().var(2, correction=0) + ln.eps) / 49
    initial_weight = factor[:, None, :] * initial.transpose(1, 2)
    parts = [
        apply_gain(v.ln_pre, (initial_weight @ r).squeeze(1))
        for r in (rgb, raw.double() - rgb, pos)
    ]
    h = v.ln_pre.bias.double()
    constant = h + offsets.sum(0)
    den_weight = factor.sum(1, keepdim=True)
    parts.append(den_weight * constant)
    for i, signal in enumerate(signals):
        parts.append(
            (factor[:, None, :] @ signal.double()).squeeze(1) - den_weight * offsets[i]
        )
    table = apply_gain(ln, torch.stack(parts, 1))
    table = torch.cat((table, ln.bias.double().expand(len(x), 1, -1)), 1)
    assert table.size(1) == len(NAMES)
    if check:
        expected = ln(x).double().mean(1)
        torch.testing.assert_close(table.sum(1), expected, atol=1e-4, rtol=1e-5)
        torch.testing.assert_close(ln(x)[0], ln(x[:1])[0], atol=1e-6, rtol=0)
    wv = last.attn.in_proj_weight.chunk(3)[2].double()
    op = {
        "out": last.attn.out_proj.weight.double(),
        "gain": v.ln_post.weight.double(),
        "proj": v.proj.double(),
    }
    u = freeze.linear(F.linear(table, wv), op)
    vals = F.linear(ln(x), wv.float()).view(len(x), 49, 12, 64).transpose(1, 2)
    baseline = freeze.pool(vals.double(), attn.double(), op)
    return u / baseline.norm(dim=1)[:, None, None]


@torch.inference_mode()
def run(role, revision):
    io.setup()
    _, parts, info = readout.read(role, revision)
    ref = parts[:, 0]
    old, _ = freeze.source(role)
    files = io.paths()[0 if role == "sketch" else 1]
    ck = next(
        Path("/kaggle/input/datasets/nguynminhhiuu/clipvit32").rglob("ViT-B-32.pt")
    )
    reader = io.visual.VisualReadouts(ck)
    offsets = torch.stack(
        [item for layer in reader.blocks[:-1] for item in origin(layer)]
    )
    mu = torch.tensor(io.CLIP_MEAN, device="cuda")[:, None, None]
    sd = torch.tensor(io.CLIP_STD, device="cuda")[:, None, None]
    out = torch.empty(len(files), len(NAMES), 512, dtype=torch.float32)
    n, worst = 0, 0.0
    for j, b in enumerate(
        io.threaded_batches(io.Pixels(io.CACHE / "pixels", files), 64, 2, True)
    ):
        x = b.cuda(non_blocking=True).permute(0, 3, 1, 2).contiguous().float() / 255
        sl = slice(n, n + len(x))
        p = separate(
            reader, (x - mu) / sd, old["attention"][sl].cuda(), offsets, j == 0
        ).float()
        err = (p.double().sum(1) - ref[sl]).abs().max()
        worst = max(worst, float(err))
        assert torch.isfinite(p).all() and worst < 2e-5, worst
        out[sl].copy_(p)
        n += len(x)
        if j % 64 == 0:
            print(role, n, worst, flush=True)
    assert n == len(files) and all(
        not t.requires_grad and t.grad is None for t in reader.visual.parameters()
    )
    path = io.META / ("origins-" + role + ".pt")
    torch.save(out, path)
    m = {
        "role": role,
        "n": n,
        "source": io.sha(Path(__file__)),
        "plan": io.sha(PLAN),
        "branch": BRANCH,
        "base_commit": revision,
        "original": info,
        "worst": worst,
        "sha256": io.sha(path),
    }
    path.with_suffix(".json").write_text(json.dumps(m, indent=2))
    print("ready", role, n, worst, flush=True)


def read(role, revision):
    path = io.META / ("origins-" + role + ".pt")
    m = json.loads(path.with_suffix(".json").read_bytes())
    assert m["base_commit"] == revision and m["branch"] == BRANCH and m["role"] == role
    assert (
        m["plan"] == io.sha(PLAN)
        and m["sha256"] == io.sha(path)
        and m["source"] == io.sha(Path(__file__))
    )
    native, parts, ref = readout.read(role, revision)
    assert m["original"] == ref
    data = torch.load(path, map_location="cpu", weights_only=True, mmap=True).cuda()
    assert data.shape == (len(native), len(NAMES), 512)
    torch.testing.assert_close(
        data.sum(1, dtype=torch.double), parts[:, 0], atol=2e-5, rtol=0
    )
    return native, data, m


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2])
