"""Does an input-defined spatial direction still dominate the last query map in both domains?"""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.contrast_query_constraint import study
from tf_sbir.sketch_contrast_transport import axis

PLAN = ("On unmodified images, contrast the logit energy share of the input cue in sketch "
        "versus matched photo. Test whether the cue follows the dominant final key direction "
        "more closely on sketches. Control with permuted locations and leading patch directions "
        "from blocks 8 and 11. Retain both galleries. No scoring or algorithm selection.")
data, ar = study.data, study.ar
AXES = ("input", "permutation", "middle", "final")
COLS = ("logit_share", "operator_share", "squared_row_alignment", "spatial_cos2")


def leading(z):
    centered = z.double()-z.double().mean(1, keepdim=True)
    gram = centered @ centered.transpose(1, 2)
    return torch.linalg.eigh(gram).eigenvectors[:, :, -1]


def analyze(reader, pixels):
    v, last = reader.visual, reader.blocks[-1]
    raw = v.conv1(pixels).flatten(2).transpose(1, 2)
    raw = torch.cat((v.class_embedding.expand(len(pixels), 1, -1), raw), dim=1)+v.positional_embedding
    u = axis(raw[:, 1:], v.ln_pre.eps).squeeze(-1).T.double()
    order = torch.randperm(u.shape[1], generator=torch.Generator().manual_seed(42)).to(u.device)
    x = v.ln_pre(raw).transpose(0, 1)
    initial = last.ln_1(x[0])
    for i, layer in enumerate(reader.blocks[:-1], 1):
        x = layer(x)
        if i==8:
            middle = x[1:].transpose(0, 1)
            middle = middle-middle.mean(-1, keepdim=True)
            pc8 = leading(middle)
    current = last.ln_1(x[0])
    patches = last.ln_1(x[1:]).transpose(0, 1)
    att = last.attn
    n, sites, width = patches.shape
    heads, r = att.num_heads, width//att.num_heads
    q, k, _ = att.in_proj_weight.chunk(3)
    q = q.reshape(heads, r, width).double()
    keys = F.linear(patches, k).reshape(n, sites, heads, r).transpose(1, 2).double()
    keys = keys-keys.mean(2, keepdim=True)
    delta = torch.einsum("hrd,nd->nhr", q, (initial-current).double())
    logits = torch.einsum("nhpr,nhr->nhp", keys, delta)
    # B = centered_keys @ W_Q. Pairwise row inner products can be
    # computed without materializing the 49 x 768 map for each head.
    gram = keys @ (q @ q.transpose(-1, -2)) @ keys.transpose(-1, -2)
    directions = torch.stack((u, u[:, order], pc8, leading(patches)), dim=1)
    v = F.normalize(directions-directions.mean(2, keepdim=True), dim=2)
    energy = torch.einsum("nsp,nhpq,nsq->nsh", v, gram, v)
    trace = gram.diagonal(dim1=-1, dim2=-2).sum(-1)[:, None].clamp_min(1e-30)
    score = torch.einsum("nsp,nhp->nsh", v, logits)
    share = score.square()/logits.square().sum(2)[:, None].clamp_min(1e-30)
    dot = torch.einsum("nsp,nhpq,nq->nsh", v, gram, v[:, -1])
    row = dot.square()/(energy*energy[:, -1:]).clamp_min(1e-30)
    spatial = (v*v[:, -1:]).sum(2).square()
    return torch.stack((share.mean(2), (energy/trace).mean(2), row.mean(2), spatial), dim=2).float()


@torch.inference_mode()
def run(split, commit):
    data.setup()
    _, _, ql, gl, paths, classes, coverage = data.evaluate.load_split(data.base.CACHE, split)
    reader = ar.earlier.pilot.common.capture.reader()
    arrays, stats = {}, {}
    for role in ("sketch", "photo"):
        hist = []
        for i, pixels in enumerate(ar.earlier.batches(paths[role])):
            hist.append(analyze(reader, pixels))
            if i%96 == 0:
                print(role, i, flush=True)
        z = torch.cat(hist)
        assert torch.isfinite(z).all() and z.min() >= 0 and z.max() < 1.00001
        assert z.shape == (len(paths[role]), len(AXES), len(COLS))
        arrays[role] = z.cpu().numpy()
        stats[role] = arrays[role].mean(0, dtype=float).tolist()
        print(role, np.round(stats[role], 4), flush=True)
    assert not any(p.requires_grad or p.grad is not None for p in reader.visual.parameters())
    src = study.original.pilot.origin.previous.original.match(paths, ql, gl)
    arrays.update(query_index=np.arange(len(ql)), class_id=ql.numpy(), source_id=src.cpu().numpy())
    f = data.OUT/f"domains-{split}.npz"
    np.savez_compressed(f, **arrays)
    sources = {**study.sources(), **study.original.common.sources(Path(__file__))}
    data.encode.write_json(f.with_suffix(".json"), dict(
        split=split, classes=classes, queries=len(ql), photos=len(gl), coverage=coverage, anchors=0, seed=42,
        device=torch.cuda.get_device_name(), commit=commit, branch=study.BRANCH, sources=sources, plan=PLAN,
        results=stats, axes=AXES, columns=COLS, npz_sha256=data.encode.sha(f)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=("sketchy_1", "sketchy_2"))
    p.add_argument("commit")
    args = p.parse_args()
    run(args.split, args.commit)
