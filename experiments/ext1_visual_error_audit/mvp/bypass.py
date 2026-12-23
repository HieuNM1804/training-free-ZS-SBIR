"""A 2 x 2 intervention on the two sublayers of block 11. Frozen Ext-1 readout."""

import json
import sys
from pathlib import Path

import torch

from experiments.ext1_visual_error_audit import capture as io
from experiments.ext1_visual_error_audit import trajectory

PROTOCOL = io.ROOT / "docs/results/ext1-visual-error-audit/bypass-protocol.md"
BRANCH = "research/penultimate-attention-bypass"
NAMES = ("00", "01", "10", "11")


def corners(reader, seq, filters, check):
    block = reader.blocks[-2]
    t = seq + block.attention(block.ln_1(seq))
    u = t + block.mlp(block.ln_2(t))
    # In the candidate each patch is processed alone, with no attention or CLS input.
    patches = seq[1:]
    bypass = patches + block.mlp(block.ln_2(patches))
    out = {
        "00": io.fixed.read(reader, patches, filters),
        "10": io.fixed.read(reader, t[1:], filters),
        "11": io.fixed.read(reader, u[1:], filters),
        "01": io.fixed.read(reader, bypass, filters),
    }
    if check:
        direct = seq + block.mlp(block.ln_2(seq))
        torch.testing.assert_close(direct[1:], bypass, atol=1e-5, rtol=1e-5)
        single = patches[:, :1].contiguous()
        single = single + block.mlp(block.ln_2(single))
        torch.testing.assert_close(
            out["01"][:1], io.fixed.read(reader, single, filters), atol=1e-5, rtol=0
        )
        torch.testing.assert_close(u, block(seq), atol=1e-5, rtol=0)
    return out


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
    err = {"00": 0.0, "10": 0.0, "11": 0.0}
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
        for key, k in (("00", 20), ("10", 21), ("11", 22)):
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
    path = io.META / ("bypass-" + role + ".pt")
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
