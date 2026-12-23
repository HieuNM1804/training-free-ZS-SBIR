"""Separate preference for CLS from uneven reads among patches in block 11."""

import json
import sys
from pathlib import Path

import torch
from torch.nn import functional as F

from experiments.ext1_visual_error_audit import capture as io
from experiments.ext1_visual_error_audit import trajectory
from experiments.ext1_visual_error_audit.mvp import broadcast_eval

PROTOCOL = io.ROOT / "docs/results/ext1-visual-error-audit/broadcast-cls-protocol.md"
BRANCH = "research/broadcast-sources"
NAMES = tuple(a + b + c for a in "01" for b in "CP" for c in "01")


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
    mean = v[:, :, 1:].mean(2)
    excess = (p[:, :, :1] - 1 / n) * (v[:, :, 0] - mean)
    label = F.linear(excess.flatten(1), a.out_proj.weight)
    patch = F.linear(
        (p[:, :, 1:].unsqueeze(-2) @ (v[:, :, 1:] - mean.unsqueeze(2))).flatten(1),
        a.out_proj.weight,
    )
    torch.testing.assert_close(label + patch, selection[0], rtol=2e-5, atol=1e-5)
    out = {
        "111": io.fixed.read(reader, (t + original)[1:], filters),
        "000": io.fixed.read(reader, base, filters),
    }
    for key in NAMES:
        z = base + uniform if key[0] == "1" else base
        z = z + (label if key[1] == "C" else patch).unsqueeze(0)
        if key[2] == "1":
            z = z + local
        out[key] = io.fixed.read(reader, z, filters)
    if check:
        solo, _ = corners(reader, seq[:, :1].contiguous(), filters, False)
        for key in NAMES:
            torch.testing.assert_close(solo[key], out[key][:1], atol=1e-5, rtol=1e-5)
    C = label.double()
    P = patch.double()
    G = C + P
    norm = G.norm(dim=1)
    diag = torch.column_stack(
        [
            C.norm(dim=1) / norm,
            P.norm(dim=1) / norm,
            F.cosine_similarity(C, P),
            (C * G).sum(1) / norm.square(),
            (P * G).sum(1) / norm.square(),
            (G - selection[0].double()).abs().amax(1),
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
        for key, k in (("000", "000"), ("111", "111")):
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
    path = io.META / ("broadcast-cls-" + role + ".pt")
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
