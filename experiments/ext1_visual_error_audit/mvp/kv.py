"""A 2 x 2 intervention on the final patch-writing MLP. Frozen Ext-1 readout."""

import json
import sys
from pathlib import Path

import torch
from torch.nn import functional as F

from experiments.ext1_visual_error_audit import capture as io
from experiments.ext1_visual_error_audit import trajectory
from experiments.ext1_visual_error_audit.mvp import freeze

PROTOCOL = io.ROOT / "docs/results/ext1-visual-error-audit/kv-protocol.md"
BRANCH = "research/penultimate-key-value"
NAMES = ("00", "01", "10", "11")


def corners(reader, seq, filters, check):
    block, last = reader.blocks[-2:]
    x = seq + block.attention(block.ln_1(seq))
    y = x + block.mlp(block.ln_2(x))
    norm = [last.ln_1(h[1:]).transpose(0, 1) for h in (x, y)]
    maps = [F.linear(t, filters).transpose(1, 2).softmax(-1) for t in norm]
    vectors = {
        str(i) + str(j): io.fixed.pool(reader, norm[j], maps[i])
        for i in (0, 1)
        for j in (0, 1)
    }
    if check:
        # Recompute the mixed corner explicitly with the stored value projection.
        att = last.attn
        v = (
            F.linear(norm[1], att.in_proj_weight.chunk(3)[2])
            .view(len(norm[1]), 49, 12, 64)
            .transpose(1, 2)
        )
        msg = (maps[0][..., None] * v).sum(2)
        op = {
            "out": att.out_proj.weight,
            "gain": reader.visual.ln_post.weight,
            "proj": reader.visual.proj,
        }
        other = F.normalize(freeze.linear(msg.flatten(1), op), dim=1)
        torch.testing.assert_close(other, vectors["01"], atol=1e-5, rtol=0)
        # Only the token dimension may couple within an input.
        solo = io.fixed.pool(reader, norm[1][:1], maps[0][:1])
        torch.testing.assert_close(solo, vectors["01"][:1], atol=1e-5, rtol=0)
    return vectors


@torch.inference_mode()
def run(role, revision):
    io.setup()
    prior, meta = trajectory.read(role, "patch")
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
    err = {"00": 0.0, "11": 0.0}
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
        vectors = corners(reader, z, bank, j == 0)
        for key in NAMES:
            h = vectors[key]
            torch.testing.assert_close(
                h.norm(dim=1), torch.ones_like(h[:, 0]), atol=1e-5, rtol=0
            )
            out[key].append(h.cpu())
        for key, k in (("00", 21), ("11", 22)):
            err[key] = max(
                err[key], float((out[key][-1] - prior[k, n : n + len(x)]).abs().max())
            )
            assert err[key] < 1e-6
        n += len(x)
        if j % 64 == 0:
            print(role, n, err, flush=True)
    assert n == len(files) and all(
        not t.requires_grad and t.grad is None for t in v.parameters()
    )
    path = io.META / ("kv-" + role + ".pt")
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
        "sha256": io.sha(path),
    }
    path.with_suffix(".json").write_text(json.dumps(m, indent=2))
    print("ready", role, n, err, flush=True)


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2])
