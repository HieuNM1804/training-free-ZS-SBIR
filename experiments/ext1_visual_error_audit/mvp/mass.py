"""Decompose attenuation by CLS in one frozen block. Ext-1 diagnostics only."""

import json
import sys
from pathlib import Path

import torch

from experiments.ext1_visual_error_audit import capture as io
from experiments.ext1_visual_error_audit import trajectory
from experiments.ext1_visual_error_audit.mvp import repel, repel_eval

PROTOCOL = io.ROOT / "docs/results/ext1-visual-error-audit/mass-protocol.md"
BRANCH = "research/cls-attention-mass"
NAMES = ("image", "position", "head")


def corners(reader, seq, filters, check):
    block = reader.blocks[-2]
    logits, v = repel.attend(block, seq)
    w = logits.softmax(-1)
    p = w[..., :1]
    g = 1 - p
    conditional = logits[..., 1:].softmax(-1) @ v[:, :, 1:]
    zero = w @ v - p * v[:, :, :1]
    position = g.mean(1, keepdim=True)
    head = g.mean(2, keepdim=True)
    image = g.mean((1, 2), keepdim=True)
    messages = {
        "image": image * conditional,
        "position": position * conditional,
        "head": head * conditional,
        "zero": zero,
        "mask": conditional,
    }
    out = {k: repel.decode(reader, seq, filters, t) for k, t in messages.items()}
    out["fixed"] = io.fixed.read(reader, block(seq)[1:], filters)
    if check:

        def close(x, y):
            torch.testing.assert_close(x, y, atol=1e-5, rtol=2e-5)

        close(
            g,
            torch.sigmoid(
                torch.logsumexp(logits[..., 1:], dim=-1, keepdim=True) - logits[..., :1]
            ),
        )
        close(zero, g * conditional)
        close(position.mean(2, keepdim=True), image)
        close(head.mean(1, keepdim=True), image)
        solo, _ = corners(reader, seq[:, :1].contiguous(), filters, False)
        for k in NAMES:
            close(solo[k], out[k][:1])
    d = g.double().squeeze(-1)
    u = d.mean((1, 2))
    dx = d - u[:, None, None]
    row = dx.mean(1, keepdim=True)
    col = dx.mean(2, keepdim=True)
    var = lambda t: t.square().mean((1, 2))
    s = torch.column_stack(
        [u, u.square(), var(dx), var(row), var(col), var(dx - row - col)]
    )
    torch.testing.assert_close(s[:, 2], s[:, 3:].sum(1), atol=1e-12, rtol=0)
    return out, s.cpu()


@torch.inference_mode()
def run(role, revision):
    io.setup()
    prior, bm = repel_eval.collect(role)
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
    err = {k: 0.0 for k in ("fixed", "zero", "mask")}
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
        for key, previous_error in err.items():
            err[key] = max(
                previous_error,
                float((vectors[key].cpu() - prior[key][n : n + len(x)]).abs().max()),
            )
            assert err[key] < 1e-6
        n += len(x)
        if j % 64 == 0:
            print(role, n, err, flush=True)
    assert n == len(files) and all(
        not t.requires_grad and t.grad is None for t in v.parameters()
    )
    path = io.META / ("mass-replay-" + role + ".pt")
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
