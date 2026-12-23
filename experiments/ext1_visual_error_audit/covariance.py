"""Within-image QuickGELU covariance in the unmodified Ext-1 fixed-prefix descriptor."""
from pathlib import Path
import json
import sys

import torch
from torch.nn import functional as F
from experiments.ext1_visual_error_audit import capture as io
from experiments.ext1_visual_error_audit.mvp import freeze

PLAN = io.ROOT / "docs/results/ext1-visual-error-audit/covariance-protocol.md"
BRANCH = "research/sbir-gate-covariance"


def split(reader, x, weights, ref):
    block, last = reader.blocks[-2:]
    v = reader.visual
    x = x + block.attention(block.ln_1(x))
    base = x[1:].transpose(0, 1)
    u = block.mlp.c_fc(block.ln_2(x))[1:].transpose(0, 1)
    g = torch.sigmoid(1.702 * u)
    actual = u * g
    y = base + block.mlp.c_proj(actual)
    ln = last.ln_1
    inv = torch.rsqrt(y.var(-1, correction=0) + ln.eps)
    mass = weights * inv[:, None]
    scale = mass.sum(-1, keepdim=True)
    p = mass / scale
    mean = (p @ u) * (p @ g)
    cov = p @ actual - mean
    # Channels of the W_V projection are disjoint between heads.
    h = last.attn.num_heads
    wv = last.attn.in_proj_weight.chunk(3)[-1].view(h, -1, base.size(-1))
    op = dict(out=last.attn.out_proj.weight, gain=v.ln_post.weight, proj=v.proj)
    def send(z, bias=False):
        a = (z - z.mean(-1, keepdim=True)) * ln.weight * scale
        if bias:
            a = a + ln.bias
        value = torch.einsum("bhw,hdw->bhd", a, wv)
        return freeze.linear(value.flatten(1), op)
    r = send(p @ base + block.mlp.c_proj.bias, True)
    m = send(F.linear(mean, block.mlp.c_proj.weight))
    c = send(F.linear(cov, block.mlp.c_proj.weight))
    parts = torch.stack((r, m, c), 1)
    parts = parts / parts.sum(1).norm(dim=-1)[:, None, None]
    err = (parts.sum(1) - ref).abs().max()
    # Cov(u, sigmoid(u)) is nonnegative for every positive measure.
    return parts, err, cov.min(), cov.mean((1, 2))


@torch.inference_mode()
def run(role, revision):
    io.setup()
    ref, info = freeze.source(role)
    files = io.paths()[0 if role == "sketch" else 1]
    ck = next(Path("/kaggle/input/datasets/nguynminhhiuu/clipvit32").rglob("ViT-B-32.pt"))
    reader = io.visual.VisualReadouts(ck)
    v = reader.visual
    mu = torch.tensor(io.CLIP_MEAN, device="cuda")[:, None, None]
    sd = torch.tensor(io.CLIP_STD, device="cuda")[:, None, None]
    vecs, energy = [], []
    n, worst, low = 0, 0., 1.
    for j, b in enumerate(io.threaded_batches(io.Pixels(io.CACHE/"pixels", files), 64, 2, True)):
        x = b.cuda(non_blocking=True).permute(0, 3, 1, 2).contiguous().float() / 255
        y = v.conv1((x-mu)/sd).flatten(2).transpose(1, 2)
        z = v.ln_pre(torch.cat((v.class_embedding.expand(len(y), 1, -1), y), 1)
                     + v.positional_embedding).transpose(0, 1)
        for layer in reader.blocks[:-2]:
            z = layer(z)
        sl = slice(n, n + len(b))
        parts, err, floor, cov_mean = split(reader, z, ref["attention"][sl].cuda(), ref["visual"][sl].cuda())
        n += len(b)
        worst, low = max(worst, float(err)), min(low, float(floor))
        assert worst < 1e-5 and low > -1e-4 and torch.isfinite(parts).all(), (worst, low)
        vecs.append(parts.cpu())
        energy.append(cov_mean.cpu())
        if j % 64 == 0:
            print(role, n, worst, low, flush=True)
    assert n == len(files)
    path = io.META / ("covariance-" + role + ".pt")
    torch.save(dict(parts=torch.cat(vecs), cov=torch.cat(energy)), path)
    m = dict(source=io.sha(Path(__file__)), plan=io.sha(PLAN), reference=info["tensors"][role],
             worst=worst, floor=low, n=n, sha256=io.sha(path), role=role,
             base_commit=revision, branch=BRANCH)
    path.with_suffix(".json").write_text(json.dumps(m, indent=2))
    print("ready", role, n, worst, low, flush=True)


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2])
