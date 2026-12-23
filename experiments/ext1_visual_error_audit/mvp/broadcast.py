"""Audit the broadcast and position-specific portions of a frozen block-11 write."""

import json
import sys
from pathlib import Path

import torch
from torch.nn import functional as F

from experiments.ext1_visual_error_audit import capture as io
from experiments.ext1_visual_error_audit import trajectory
from experiments.ext1_visual_error_audit.mvp import paths_eval

PROTOCOL = io.ROOT / "docs/results/ext1-visual-error-audit/broadcast-protocol.md"
BRANCH = "research/broadcast-sources"
NAMES = tuple(f"{i:03b}" for i in range(8))


def corners(reader, seq, filters, check):
    block = reader.blocks[-2]
    ln = block.ln_1(seq)
    att = block.attention(ln)
    t = seq + att
    original = block.mlp(block.ln_2(t))
    base = (seq + original)[1:]
    message = att[1:]
    a = block.attn
    n, b, w = seq.shape
    h = a.num_heads
    c = w // h
    assert n == 50 and w == 768 and c == 64
    q, k, v = (
        F.linear(ln.transpose(0, 1), a.in_proj_weight, a.in_proj_bias)
        .view(b, n, 3, h, c)
        .permute(2, 0, 3, 1, 4)
        .unbind(0)
    )
    weights = ((q[:, :, 1:] @ k.transpose(-1, -2)) * (c**-0.5)).softmax(-1)
    p = weights.mean(2)
    shared = message.mean(0, keepdim=True)
    uniform = a.out_proj(v.mean(2).flatten(1)).unsqueeze(0)
    selection = shared - uniform
    local = message - shared
    if check:
        re = a.out_proj((weights @ v).transpose(1, 2).reshape(b, n - 1, w)).transpose(
            0, 1
        )
        torch.testing.assert_close(re, message, rtol=2e-5, atol=1e-5)
        g = F.linear(((p - 1 / n).unsqueeze(-2) @ v).flatten(1), a.out_proj.weight)
        torch.testing.assert_close(g, selection[0], rtol=2e-5, atol=1e-5)
        torch.testing.assert_close(
            local.mean(0), torch.zeros_like(shared[0]), rtol=0, atol=2e-6
        )
    out = {}
    for key in NAMES:
        z = base
        for bit, part in zip(key, (uniform, selection, local), strict=True):
            if bit == "1":
                z = z + part
        if key == "111":
            native = (t + original)[1:]
            if check:
                torch.testing.assert_close(z, native, rtol=1e-5, atol=2e-5)
            z = native
        out[key] = io.fixed.read(reader, z, filters)
    if check:
        solo, _ = corners(reader, seq[:, :1].contiguous(), filters, False)
        for key in NAMES:
            torch.testing.assert_close(solo[key], out[key][:1], atol=1e-5, rtol=1e-5)
    common = shared.double()[0]
    u = uniform.double()[0]
    energy = common.square().sum(-1)
    total = message.double().square().sum(-1).mean(0)
    mass = p.double()
    eff = 1 / mass.square().sum(-1)
    peak = mass.amax(-1)
    patch = mass[..., 1:]
    patch_eff = patch.sum(-1).square() / patch.square().sum(-1)
    diag = torch.column_stack(
        [
            energy / total,
            eff.mean(1),
            mass[..., 0].mean(1),
            (u * common).sum(1) / energy,
            peak.mean(1),
            peak.amax(1),
            patch_eff.mean(1),
            (common - u).norm(dim=-1) / common.norm(dim=-1),
        ]
    )
    assert torch.isfinite(diag).all()
    return out, diag.cpu()


@torch.inference_mode()
def run(role, revision):
    io.setup()
    prior, bm = paths_eval.collect(role)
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
    err = {"000": 0.0, "111": 0.0}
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
        for key, k in (("000", "01"), ("111", "11")):
            err[key] = max(
                err[key], float((out[key][-1] - prior[k][n : n + len(x)]).abs().max())
            )
            assert err[key] < 1e-6
        n += len(x)
        if j % 64 == 0:
            print(role, n, err, flush=True)
    assert n == len(files) and all(
        not t.requires_grad and t.grad is None for t in v.parameters()
    )
    path = io.META / ("broadcast-" + role + ".pt")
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
