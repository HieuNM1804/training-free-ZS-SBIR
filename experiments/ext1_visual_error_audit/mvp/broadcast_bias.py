"""Factor the uniform block-11 contribution into a learned affine offset and a variable term."""

import json
import sys
from pathlib import Path

import torch
from torch.nn import functional as F

from experiments.ext1_visual_error_audit import capture as io
from experiments.ext1_visual_error_audit import trajectory
from experiments.ext1_visual_error_audit.mvp import broadcast_eval

PROTOCOL = io.ROOT / "docs/results/ext1-visual-error-audit/broadcast-bias-protocol.md"
BRANCH = "research/broadcast-sources"
NAMES = tuple(a + b + c for a in "BZ" for b in "01" for c in "01")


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
    wv = a.in_proj_weight.chunk(3)[2]
    bv = a.in_proj_bias.chunk(3)[2]
    v = F.linear(ln, wv, bv)
    shared = message.mean(0, keepdim=True)
    uniform = a.out_proj(v.mean(0))
    selection = shared - uniform.unsqueeze(0)
    local = message - shared
    bias = block.ln_1.bias
    const = a.out_proj(F.linear(bias, wv, bv)).expand(b, -1)
    variable = F.linear(F.linear(ln.mean(0) - bias, wv), a.out_proj.weight)
    torch.testing.assert_close(const + variable, uniform, atol=1e-5, rtol=2e-5)
    out = {
        "111": io.fixed.read(reader, (t + original)[1:], filters),
        "000": io.fixed.read(reader, base, filters),
    }
    for key in NAMES:
        z = base + (const if key[0] == "B" else variable).unsqueeze(0)
        if key[1] == "1":
            z = z + selection
        if key[2] == "1":
            z = z + local
        out[key] = io.fixed.read(reader, z, filters)
    if check:
        solo, _ = corners(reader, seq[:, :1].contiguous(), filters, False)
        for key in NAMES:
            torch.testing.assert_close(solo[key], out[key][:1], atol=1e-5, rtol=1e-5)
    fixed = const.double()
    dynamic = variable.double()
    whole = fixed + dynamic
    norm = whole.norm(dim=1)
    diag = torch.column_stack(
        [
            fixed.norm(dim=1) / norm,
            dynamic.norm(dim=1) / norm,
            F.cosine_similarity(fixed, dynamic),
            (fixed * whole).sum(1) / norm.square(),
            (dynamic * whole).sum(1) / norm.square(),
            (whole - uniform.double()).abs().amax(1),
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
    path = io.META / ("broadcast-bias-" + role + ".pt")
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
