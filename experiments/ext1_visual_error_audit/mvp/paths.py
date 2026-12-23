"""A 2 x 2 intervention on the two attention paths of block 11. Frozen Ext-1 readout."""

import json
import sys
from pathlib import Path

import torch

from experiments.ext1_visual_error_audit import capture as io
from experiments.ext1_visual_error_audit import trajectory
from experiments.ext1_visual_error_audit.mvp import bypass_eval

PROTOCOL = io.ROOT / "docs/results/ext1-visual-error-audit/paths-protocol.md"
BRANCH = "research/attention-write-or-control"
NAMES = ("00", "01", "10", "11")


def corners(reader, seq, filters, check):
    block = reader.blocks[-2]
    att = block.attention(block.ln_1(seq))
    t = seq + att
    original = block.mlp(block.ln_2(t))
    patch = seq[1:]
    off = block.mlp(block.ln_2(patch))
    states = {
        "11": (t + original)[1:],
        "00": patch + off,
        "01": patch + original[1:],
        "10": t[1:] + off,
    }
    out = {k: io.fixed.read(reader, x, filters) for k, x in states.items()}
    if check:
        for j in ("0", "1"):
            torch.testing.assert_close(
                states["1" + j] - states["0" + j], att[1:], atol=2e-5, rtol=1e-5
            )
            torch.testing.assert_close(
                states[j + "1"] - states[j + "0"],
                original[1:] - off,
                atol=2e-5,
                rtol=1e-5,
            )
        independent = seq[:, :1].contiguous()
        s = independent + block.attention(block.ln_1(independent))
        candidate = independent + block.mlp(block.ln_2(s))
        solo = io.fixed.read(reader, candidate[1:], filters)
        torch.testing.assert_close(solo, out["01"][:1], atol=1e-5, rtol=1e-5)

    def sizes(dic):
        x, y, z, w = (dic[k].double() for k in ("00", "10", "01", "11"))

        def size(m):
            return (
                m.norm(dim=1)
                if m.ndim == 2
                else m.transpose(0, 1).flatten(1).norm(dim=1)
            )

        return torch.column_stack(
            [size((w - z) - (y - x)), size(y - x), size(z - x), size(w - x)]
        )

    before = sizes(states)
    after = sizes(out)
    assert (before[:, 0] / (before[:, 1] + before[:, 2]).clamp_min(1e-12)).max() < 1e-5
    return out, torch.cat([before, after], dim=1).cpu()


@torch.inference_mode()
def run(role, revision):
    io.setup()
    prior, bm = bypass_eval.collect(role)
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
        vectors, diag = corners(reader, z, bank, j == 0)
        summaries.append(diag)
        for key in NAMES:
            h = vectors[key]
            torch.testing.assert_close(
                h.norm(dim=1), torch.ones_like(h[:, 0]), atol=1e-5, rtol=0
            )
            out[key].append(h.cpu())
        for key, k in (("00", "01"), ("11", "11")):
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
    path = io.META / ("paths-" + role + ".pt")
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
