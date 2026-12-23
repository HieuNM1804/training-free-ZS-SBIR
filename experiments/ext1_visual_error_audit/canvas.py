"""Post-hoc cross-source moments of patch groups at a frozen value readout."""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.ext1_visual_error_audit import capture as io
from experiments.ext1_visual_error_audit import disjoint, incoming, individual
from experiments.ext1_visual_error_audit.mvp import broadcast_eval

PLAN = io.ROOT / "docs/results/ext1-visual-error-audit/canvas-protocol.md"
BRANCH = "research/empty-patch-context"
NAMES = (
    "all",
    "patch",
    "cls",
    "repeated",
    "other",
    "balanced_R",
    "balanced_N",
    "conditional",
)


def values(layer, z):
    a = layer.attn
    v = F.linear(
        layer.ln_1(z), a.in_proj_weight.chunk(3)[2], a.in_proj_bias.chunk(3)[2]
    )
    return a.out_proj(v).transpose(0, 1).contiguous()


def subset(t, mask, m):
    x = t.double()
    n = mask.sum(1, keepdim=True)
    assert (n >= 1).all() and ((n >= m) & (m >= 1)).all()
    u = (x * mask[..., None]).sum(1) / n
    var = ((x - u[:, None]).square().sum(-1) * mask).sum(1) / n[:, 0]
    extra = (n - m).flatten() * var / (m * (n - 1).clamp_min(1)).flatten()
    return u, extra


def center(flat, initial, keys, mask, fold):
    q, _ = mask.nonzero(as_tuple=True)
    k = keys + fold[q].long() * (49 * 256**3)
    _, ids, num = torch.unique(k, return_inverse=True, return_counts=True)
    assert len(flat) == len(q) == len(ids)

    def groupsum(v):
        av = torch.zeros((len(num), v.shape[1]), device="cuda", dtype=torch.float64)
        for lo in range(0, len(v), 8192):
            s = slice(lo, lo + 8192)
            av.index_add_(0, ids[s], v[s].double())
        return av / num[:, None]

    before = groupsum(initial)
    after = groupsum(flat)
    out = torch.zeros((len(mask), 768), device="cuda", dtype=torch.double)
    error = out.new_zeros(())
    for lo in range(0, len(q), 8192):
        s = slice(lo, lo + 8192)
        error = torch.maximum(error, (initial[s] - before[ids[s]]).abs().max())
        out.index_add_(0, q[s], flat[s] - after[ids[s]])
    assert error.item() < 1e-5
    for f in (0, 1):
        assert out[fold == f].sum(0).abs().max() < 1e-6
    return out / mask.sum(1, keepdim=True), [
        error.item(),
        len(num),
        num.min().item(),
        num.max().item(),
    ]


def summarize(vectors, corr, role, src, gl, fold):
    qclass = gl[src]
    index = (fold[src] * 25 + qclass).cuda().long()
    w = (1 / (50 * src.bincount()[src].double())).cuda()
    torch.testing.assert_close(
        torch.zeros(50, device="cuda", dtype=torch.double).index_add_(0, index, w),
        torch.ones(50, device="cuda", dtype=torch.double),
        atol=1e-8,
        rtol=0,
    )
    book = []
    sq = []
    for key in NAMES if role == "sketch" else ["all"]:
        x = vectors[key].double()
        if role == "photo":
            x = x[src]
        mu = x.new_zeros((50, 768)).index_add_(0, index, x * w[:, None])
        e = x.square().sum(1) + corr.get(key, 0)
        e = x.new_zeros(50).index_add_(0, index, e * w)
        assert (e - mu.square().sum(1)).min() >= -1e-7
        book.append(mu.cpu().numpy())
        sq.append(e.cpu().numpy())
    return np.stack(book), np.stack(sq)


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
    flat = []
    keys = []
    masks = []
    initial = []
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
        if role == "sketch":
            mask = incoming.groups(x) > 1
            masks.append(mask)
            rgb = pix[:, :, ::32, ::32].flatten(2).long()
            colors = rgb[:, 0] * 65536 + rgb[:, 1] * 256 + rgb[:, 2]
            keys.append((colors + torch.arange(49, device="cuda") * 256**3)[mask])
            initial.append(z[1:].transpose(0, 1)[mask])
        for block in reader.blocks[:-2]:
            z = block(z)
        layer = reader.blocks[-2]
        table = values(layer, z)
        control = io.fixed.read(reader, layer(z)[1:], filters)
        error = max(
            error, float((control.cpu() - ref["111"][n : n + len(x)]).abs().max())
        )
        assert error < 1e-6
        row = {"all": table.double().mean(1)}
        if role == "sketch":
            m = torch.minimum(mask.sum(1), (~mask).sum(1)).unsqueeze(1)
            r, vr = subset(table[:, 1:], mask, m)
            a, va = subset(table[:, 1:], ~mask, m)
            p = table[:, 1:].double().mean(1)
            nr = mask.sum(1, keepdim=True)
            torch.testing.assert_close(
                (r * nr + a * (49 - nr)) / 49, p, rtol=0, atol=1e-10
            )
            row.update(
                patch=p, cls=table[:, 0].double(), repeated=r, other=a, vr=vr, va=va
            )
            flat.append(table[:, 1:][mask])
        stats.append(row)
        n += len(x)
        if j % 64 == 0:
            print(role, n, error, flush=True)
    assert n == len(files)
    _, gl, src = io.labels()
    split = disjoint.partition(src.numpy(), gl.numpy())
    old, digest = individual.auxiliary("individual-sketch")
    np.testing.assert_array_equal(old["fold"], split)
    fold = torch.tensor(split, dtype=torch.long)
    vectors = {k: torch.cat([r[k] for r in stats]) for k in stats[0]}
    corr = {}
    check = []
    sizes = np.array([], dtype=np.int32)
    if role == "sketch":
        mask = torch.cat(masks)
        sizes = mask.sum(1).cpu().numpy()
        vectors["conditional"], check = center(
            torch.cat(flat), torch.cat(initial), torch.cat(keys), mask, fold[src].cuda()
        )
        vectors["balanced_R"] = vectors["repeated"]
        vectors["balanced_N"] = vectors["other"]
        corr = {"balanced_R": vectors["vr"], "balanced_N": vectors["va"]}
    means, moments = summarize(vectors, corr, role, src, gl, fold)
    f = io.OUT / ("canvas-" + role + ".npz")
    np.savez_compressed(
        f,
        means=means,
        moments=moments,
        sizes=sizes,
        fold=split,
        source_id=src.numpy(),
        query_index=np.arange(len(src)),
        class_id=gl[src].numpy(),
        photo_class=gl.numpy(),
    )
    sources = [
        __file__,
        PLAN,
        incoming.__file__,
        individual.__file__,
        disjoint.__file__,
        broadcast_eval.__file__,
        io.__file__,
        io.fixed.__file__,
        io.visual.__file__,
    ]
    m = {
        "branch": BRANCH,
        "base_commit": revision,
        "seed": 42,
        "seen": 0,
        "role": role,
        "n": n,
        "split": "sketchy_1",
        "order": NAMES if role == "sketch" else ("all",),
        "reference": meta,
        "error": error,
        "groups": check,
        "individual": digest,
        "sources": {
            Path(p).relative_to(io.ROOT).as_posix(): io.sha(p) for p in sources
        },
        "coverage": io.COVERAGE,
        "checkpoint": io.visual.CHECKPOINT_SHA,
        "gpu": torch.cuda.get_device_name(),
        "sha256": io.sha(f),
    }
    f.with_suffix(".json").write_text(json.dumps(m, indent=2))
    print("ready", role, check, f.stat().st_size, flush=True)


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2])
