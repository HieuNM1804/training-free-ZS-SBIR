"""One signed relative interaction on edges from CLS to patches in block 11."""

import json
import sys
from pathlib import Path

import torch
from torch.nn import functional as F

from experiments.ext1_visual_error_audit import capture as io
from experiments.ext1_visual_error_audit import trajectory
from experiments.ext1_visual_error_audit.mvp import broadcast_eval

PROTOCOL = io.ROOT / "docs/results/ext1-visual-error-audit/repel-protocol.md"
BRANCH = "research/repelling-cls-edge"
NAMES = ("repel", "stop", "mask", "zero", "negate")


def attend(block, seq):
    a = block.attn
    n, b, w = seq.shape
    h = a.num_heads
    z = block.ln_1(seq).transpose(0, 1)
    q, k, v = (
        F.linear(z, a.in_proj_weight, a.in_proj_bias)
        .reshape(b, n, 3, h, w // h)
        .permute(2, 0, 3, 1, 4)
        .unbind(0)
    )
    scores = (q[:, :, 1:] @ k.transpose(-2, -1)) * ((w // h) ** -0.5)
    return scores, v


def relay(weights, values):
    return weights @ values + 2 * weights[..., :1] * (
        values[:, :, 1:] - values[:, :, :1]
    )


def decode(reader, seq, filters, message):
    block = reader.blocks[-2]
    att = block.attn.out_proj(message.transpose(1, 2).flatten(-2)).transpose(0, 1)
    t = seq[1:] + att
    state = t + block.mlp(block.ln_2(t))
    return io.fixed.read(reader, state, filters)


def encode(reader, seq, filters):
    scores, v = attend(reader.blocks[-2], seq)
    return decode(reader, seq, filters, relay(scores.softmax(-1), v))


def corners(reader, seq, filters, check):
    block = reader.blocks[-2]
    logits, v = attend(block, seq)
    weights = logits.softmax(-1)
    mass = weights[..., :1]
    raw = weights @ v
    d = mass * (v[:, :, 1:] - v[:, :, :1])
    zero = raw - mass * v[:, :, :1]
    messages = {
        "repel": relay(weights, v),
        "stop": raw + d,
        "mask": logits[..., 1:].softmax(-1) @ v[:, :, 1:],
        "zero": zero,
        "negate": raw - 2 * mass * v[:, :, :1],
    }
    out = {key: decode(reader, seq, filters, value) for key, value in messages.items()}
    out["fixed"] = io.fixed.read(reader, block(seq)[1:], filters)
    if check:

        def close(a, b):
            torch.testing.assert_close(a, b, rtol=3e-5, atol=2e-5)

        part = weights[..., 1:] @ v[:, :, 1:]
        close(part, zero)
        close(part + mass * v[:, :, 1:], messages["stop"])
        close(part - mass * v[:, :, :1], messages["negate"])
        close(part + mass * (2 * v[:, :, 1:] - v[:, :, :1]), messages["repel"])
        close(decode(reader, seq, filters, raw), out["fixed"])
        close(messages["mask"] * (1 - mass), part)
        a = weights[:1]
        x = v[:1]
        signed = a.clone()
        signed[..., 0] = -signed[..., 0]
        diffs = x.unsqueeze(2) - x[:, :, 1:].unsqueeze(3)
        close(
            x[:, :, 1:] + (signed.unsqueeze(-1) * diffs).sum(-2), messages["repel"][:1]
        )
        shift = x[:, :, :1].clone()
        close(relay(a, x + shift), messages["repel"][:1] + shift)
        close(relay(a, shift.expand_as(x)), shift.expand_as(messages["repel"][:1]))
        close(encode(reader, seq[:, :1].contiguous(), filters), out["repel"][:1])

    def norm(t):
        return t.double().flatten(1).norm(dim=1)

    changes = torch.column_stack(
        [
            mass.double().mean((1, 2, 3)),
            norm(2 * d) / norm(raw),
            F.cosine_similarity(out["fixed"].double(), out["repel"].double()),
            norm(messages["repel"]) / norm(raw),
        ]
    )
    assert torch.isfinite(changes).all()
    return out, changes.cpu()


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
    err = {"fixed": 0.0}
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
        for key, k in (("fixed", "111"),):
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
    path = io.META / ("repel-" + role + ".pt")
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
