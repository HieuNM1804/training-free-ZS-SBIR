"""One frozen projection of the value table at the last patch write of CLIP B/32."""

import json
import sys
from pathlib import Path

import torch
from torch.nn import functional as F

from experiments.ext1_visual_error_audit import capture as io
from experiments.ext1_visual_error_audit import trajectory
from experiments.ext1_visual_error_audit.mvp import broadcast_eval

PROTOCOL = io.ROOT / "docs/results/ext1-visual-error-audit/affine-protocol.md"
BRANCH = "research/affine-invariant-write"
NAMES = ("plane", "parallel", "token", "oru")


def remove(x, axis):
    return (
        x
        - ((x * axis).sum(-1, keepdim=True) / axis.square().sum(-1, keepdim=True))
        * axis
    )


def context(block, z):
    a = block.attn
    w = a.in_proj_weight.chunk(3)[2]
    b = a.in_proj_bias.chunk(3)[2]
    axis = a.out_proj(F.linear(block.ln_1.bias, w, b))
    # The reduction is over the 50 tokens of each image, never over a batch.
    mean = a.out_proj(F.linear(z.mean(0), w, b))
    return remove(mean, axis), axis


def encode(reader, seq, filters):
    """Inference path of trial 18. seq is the unmodified block-11 input."""
    block = reader.blocks[-2]
    z = block.ln_1(seq)
    update, _ = context(block, z)
    x = seq + block.attention(z)
    patches = (seq + block.mlp(block.ln_2(x)))[1:] + update
    return io.fixed.read(reader, patches, filters)


def corners(reader, seq, filters, check):
    block = reader.blocks[-2]
    z = block.ln_1(seq)
    att = block.attention(z)
    t = seq + att
    mlp = block.mlp(block.ln_2(t))
    base = (seq + mlp)[1:]
    a = block.attn
    n, b, w = seq.shape
    h = a.num_heads
    v = (
        F.linear(z.transpose(0, 1), a.in_proj_weight, a.in_proj_bias)
        .view(b, n, 3, h, w // h)
        .permute(2, 0, 3, 1, 4)[2]
    )
    mean = a.out_proj(v.mean(2).flatten(1))
    plane, axis = context(block, z)
    assert axis.square().sum().item() > 0
    parallel = mean - remove(mean, axis)
    # Oh et al. Eq. 3 with their feature-wise reduction and epsilon.
    oru = seq + (
        att
        - seq
        * (
            (att * seq).sum(-1, keepdim=True)
            / (seq.square().sum(-1, keepdim=True) + 1e-6)
        )
    )
    states = {
        "fixed": (t + mlp)[1:],
        "uniform": base + mean,
        "plane": base + plane,
        "parallel": base + parallel,
        "token": base + remove(att[1:], axis),
        "oru": (oru + block.mlp(block.ln_2(oru)))[1:],
    }
    out = {k: io.fixed.read(reader, x, filters) for k, x in states.items()}
    if check:

        def close(x, y):
            torch.testing.assert_close(x, y, atol=1e-5, rtol=2e-5)

        close(plane + parallel, mean)
        close(remove(plane, axis), plane)
        close(plane @ F.normalize(axis, dim=0), torch.zeros_like(plane[:, 0]))
        table = a.out_proj(v.transpose(1, 2).reshape(b, n, w))
        close(remove(table.mean(1), axis), plane)
        shifts = torch.linspace(-1, 1, n, device=seq.device)[None, :, None]
        altered = table.flip(1) + (shifts + 1) * axis
        close(remove(altered.mean(1), axis), plane)
        close(encode(reader, seq[:, :1].contiguous(), filters), out["plane"][:1])
    ratio = parallel.double().square().sum(1) / mean.double().square().sum(1)
    cos = lambda x, y: F.cosine_similarity(out[x].double(), out[y].double())
    diag = torch.column_stack(
        [
            ratio,
            cos("plane", "uniform"),
            cos("parallel", "uniform"),
            cos("plane", "fixed"),
        ]
    )
    assert torch.isfinite(diag).all()
    return out, diag.cpu()


@torch.inference_mode()
def run(role, revision):
    io.setup()
    prior, bm = broadcast_eval.collect(role)
    meta = bm["original"]
    summaries = []
    assert trajectory.STAGES[21:23] == ["attention11", "mlp11"]
    files = io.paths()[0 if role == "sketch" else 1]
    ck = next(
        Path("/kaggle/input/datasets/nguynminhhiuu/clipvit32").rglob("ViT-B-32.pt")
    )
    reader = io.visual.VisualReadouts(ck)
    v, bank = reader.visual, io.fixed.filters(reader)
    mu = torch.tensor(io.CLIP_MEAN, device="cuda")[:, None, None]
    sd = torch.tensor(io.CLIP_STD, device="cuda")[:, None, None]
    out = {k: [] for k in NAMES}
    err = {"uniform": 0.0, "fixed": 0.0}
    n = 0
    for j, b in enumerate(
        io.threaded_batches(io.Pixels(io.CACHE / "pixels", files), 64, 2, True)
    ):
        x = b.cuda(non_blocking=True).permute(0, 3, 1, 2).contiguous().float() / 255
        y = v.conv1((x - mu) / sd).flatten(2).transpose(1, 2)
        z = v.ln_pre(
            torch.cat((v.class_embedding.expand(len(y), 1, -1), y), 1)
            + v.positional_embedding
        ).transpose(0, 1)
        for block in reader.blocks[:-2]:
            z = block(z)
        vectors, diag = corners(reader, z, bank, j == 0)
        summaries.append(diag)
        for key in NAMES:
            h = vectors[key]
            torch.testing.assert_close(
                h.norm(dim=1), torch.ones_like(h[:, 0]), atol=1e-5, rtol=0
            )
            out[key].append(h.cpu())
        for key, k in (("uniform", "100"), ("fixed", "111")):
            err[key] = max(
                err[key],
                float((vectors[key].cpu() - prior[k][n : n + len(x)]).abs().max()),
            )
            assert err[key] < 1e-6
        n += len(x)
        if j % 64 == 0:
            print(role, n, err, flush=True)
    assert n == len(files) and all(
        not t.requires_grad and t.grad is None for t in v.parameters()
    )
    path = io.META / ("affine-" + role + ".pt")
    torch.save({k: torch.cat(v) for k, v in out.items()}, path)
    m = {
        "role": role,
        "n": n,
        "source": io.sha(Path(__file__)),
        "plan": io.sha(PROTOCOL),
        "branch": BRANCH,
        "base_commit": revision,
        "reference": meta["input"],
        "original": meta,
        "errors": err,
        "prior": bm["sha256"],
        "changes": torch.cat(summaries).mean(0).tolist(),
        "sha256": io.sha(path),
    }
    path.with_suffix(".json").write_text(json.dumps(m, indent=2))
    print("ready", role, n, err, flush=True)


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2])
