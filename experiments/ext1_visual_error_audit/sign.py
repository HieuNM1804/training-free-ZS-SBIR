"""Separate raw within-image similarity from cross-source centered agreement."""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.ext1_visual_error_audit import capture as io
from experiments.ext1_visual_error_audit import disjoint, individual
from experiments.ext1_visual_error_audit.mvp import broadcast_eval

PLAN = io.ROOT / "docs/results/ext1-visual-error-audit/sign-protocol.md"
BRANCH = "research/cls-patch-sign-origin"
NAMES = ["X", "D", "H", "V", "T"]


def observe(layer, z):
    a = layer.attn
    h = layer.ln_1(z)
    d = F.layer_norm(z, layer.ln_1.normalized_shape, None, None, layer.ln_1.eps)
    torch.testing.assert_close(
        d * layer.ln_1.weight + layer.ln_1.bias, h, rtol=2e-5, atol=1e-5
    )
    v = F.linear(h, a.in_proj_weight.chunk(3)[2], a.in_proj_bias.chunk(3)[2])
    table = a.out_proj(v)
    points = []
    raw = []
    for t in (z, d, h, v, table):
        x = t.double()
        p = x[1:].mean(0)
        c = x[0]
        points.append(torch.stack([c, p], dim=1))
        raw.append(F.cosine_similarity(x[:1], x[1:], dim=-1).mean(0))
    return torch.stack(points, dim=1), torch.stack(raw, dim=1)


@torch.inference_mode()
def run(role, revision):
    io.setup()
    assert role in ("sketch", "photo")
    ref, meta = broadcast_eval.collect(role)
    files = io.paths()[0 if role == "sketch" else 1]
    ck = next(
        Path("/kaggle/input/datasets/nguynminhhiuu/clipvit32").rglob("ViT-B-32.pt")
    )
    reader = io.visual.VisualReadouts(ck)
    v, filters = reader.visual, io.fixed.filters(reader)
    mu = torch.tensor(io.CLIP_MEAN, device="cuda")[:, None, None]
    sd = torch.tensor(io.CLIP_STD, device="cuda")[:, None, None]
    stats = []
    pairs = []
    n = 0
    error = 0.0
    for j, b in enumerate(
        io.threaded_batches(io.Pixels(io.CACHE / "pixels", files), 64, 2, True)
    ):
        pix = b.cuda(non_blocking=True).permute(0, 3, 1, 2).contiguous()
        x = pix.float() / 255.0
        y = v.conv1((x - mu) / sd).flatten(2).transpose(1, 2)
        z = v.ln_pre(
            torch.cat((v.class_embedding.expand(len(y), 1, -1), y), 1)
            + v.positional_embedding
        ).transpose(0, 1)
        for block in reader.blocks[:-2]:
            z = block(z)
        layer = reader.blocks[-2]
        vectors, cosines = observe(layer, z)
        control = io.fixed.read(reader, layer(z)[1:], filters)
        error = max(
            error, float((control.cpu() - ref["111"][n : n + len(x)]).abs().max())
        )
        assert error < 1e-6
        stats.append(vectors)
        pairs.append(cosines)
        n += len(x)
        if j % 64 == 0:
            print(role, n, error, flush=True)
    assert n == len(files)
    _, gl, src = io.labels()
    split = disjoint.partition(src.numpy(), gl.numpy())
    old, digest = individual.auxiliary("individual-sketch")
    np.testing.assert_array_equal(old["fold"], split)
    fold = torch.tensor(split, dtype=torch.long)

    a = torch.cat(stats)
    cosine = torch.cat(pairs)
    if role == "photo":
        a = a[src]
        cosine = cosine[src]
    idx = (25 * fold[src] + gl[src]).cuda().long()
    w = (1 / (50 * src.bincount()[src].double())).cuda()
    torch.testing.assert_close(
        w.new_zeros(50).index_add_(0, idx, w), w.new_ones(50), rtol=0, atol=1e-8
    )

    def avg(x):
        shape = (len(w),) + (1,) * (x.ndim - 1)
        return (
            x.new_zeros((50, *x.shape[1:]))
            .index_add_(0, idx, x * w.reshape(shape))
            .cpu()
            .numpy()
        )

    all_T = (a[:, -1, 0] + 49 * a[:, -1, 1]) / 50
    f = io.OUT / ("sign-" + role + ".npz")
    np.savez_compressed(
        f,
        means=avg(a),
        moments=avg(a.square().sum(-1)),
        raw=avg(cosine),
        all_T=avg(all_T),
        all_T2=avg(all_T.square().sum(1)),
        fold=split,
        source_id=src.numpy(),
        query_index=np.arange(len(src)),
        class_id=gl[src].numpy(),
        photo_class=gl.numpy(),
    )
    files = [
        __file__,
        PLAN,
        individual.__file__,
        disjoint.__file__,
        broadcast_eval.__file__,
        io.__file__,
        io.visual.__file__,
        io.fixed.__file__,
    ]
    m = {
        "branch": BRANCH,
        "base_commit": revision,
        "seed": 42,
        "seen": 0,
        "role": role,
        "n": n,
        "split": "sketchy_1",
        "order": NAMES,
        "reference": meta,
        "error": error,
        "individual": digest,
        "sources": {Path(p).relative_to(io.ROOT).as_posix(): io.sha(p) for p in files},
        "coverage": io.COVERAGE,
        "checkpoint": io.visual.CHECKPOINT_SHA,
        "gpu": torch.cuda.get_device_name(),
        "sha256": io.sha(f),
    }
    f.with_suffix(".json").write_text(json.dumps(m, indent=2))
    print("ready", role, f.stat().st_size, flush=True)


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2])
