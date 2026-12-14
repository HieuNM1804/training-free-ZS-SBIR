"""How much of the contrast gap would occur under isotropic query perturbations?"""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.contrast_query_constraint import study
from tf_sbir import contrast_direction_law as measure
from tf_sbir.sketch_contrast_transport import axis

PLAN = ("Separate per-image spatial anisotropy from direction choice with the spatial sign covariance "
        "of one isotropic perturbation. Follow the same input contrast through patch covariance, "
        "keys, QK, LayerNorm scaling and realized change. Expect the paired sketch minus photo "
        "gap to remain positive after accounting for the gain-corrected isotropic expectation. "
        "All galleries, no other test images, no retrieval changes or parameter selection.")
data, ar = study.data, study.ar
COLS = ("patch", "key", "query", "affine", "actual", "patch_trace", "key_trace", "query_trace", "affine_trace")


def analyze(reader, pixels, replay=False):
    v, last = reader.visual, reader.blocks[-1]
    raw = v.conv1(pixels).flatten(2).transpose(1, 2)
    raw = torch.cat((v.class_embedding.expand(len(pixels), 1, -1), raw), dim=1)+v.positional_embedding
    u = axis(raw[:, 1:], v.ln_pre.eps).squeeze(-1).T.double()
    x = v.ln_pre(raw).transpose(0, 1)
    initial = last.ln_1(x[0])
    for layer in reader.blocks[:-1]:
        x = layer(x)
    current = last.ln_1(x[0])
    patches = last.ln_1(x[1:]).transpose(0, 1)
    att = last.attn
    n, sites, width = patches.shape
    heads, r = att.num_heads, width//att.num_heads
    q, k, _ = att.in_proj_weight.chunk(3)
    q = q.reshape(heads, r, width).double()
    keys = F.linear(patches, k).reshape(n, sites, heads, r).transpose(1, 2).double()
    return measure.analyze(u, patches, keys, q, last.ln_1.weight, initial-current, replay)


@torch.inference_mode()
def run(split, commit):
    data.setup()
    _, _, ql, gl, paths, classes, coverage = data.evaluate.load_split(data.base.CACHE, split)
    reader = ar.earlier.pilot.common.capture.reader()
    arrays, stats, errors = {}, {}, []
    for role in ("sketch", "photo"):
        hist = []
        for i, pixels in enumerate(ar.earlier.batches(paths[role])):
            v, error = analyze(reader, pixels, replay=i%96==0)
            errors.append(error)
            hist.append(v)
            if i%96 == 0:
                print(role, i, flush=True)
        z = torch.cat(hist)
        assert torch.isfinite(z).all() and z.min() >= 0 and z.max() < 1.00001
        assert z.shape == (len(paths[role]), len(COLS))
        arrays[role] = z.cpu().numpy()
        stats[role] = arrays[role].mean(0, dtype=float).tolist()
        print(role, np.round(stats[role], 4), flush=True)
    assert not any(p.requires_grad or p.grad is not None for p in reader.visual.parameters())
    src = study.original.pilot.origin.previous.original.match(paths, ql, gl)
    arrays.update(query_index=np.arange(len(ql)), class_id=ql.numpy(), source_id=src.cpu().numpy())
    f = data.OUT/f"direction-{split}.npz"
    np.savez_compressed(f, **arrays)
    sources = {**study.sources(), **study.original.common.sources(Path(__file__), Path(measure.__file__))}
    data.encode.write_json(f.with_suffix(".json"), dict(
        split=split, classes=classes, queries=len(ql), photos=len(gl), coverage=coverage, anchors=0, seed=42,
        device=torch.cuda.get_device_name(), commit=commit, branch=study.BRANCH, sources=sources, plan=PLAN,
        results=stats, errors=torch.stack(errors).amax(0).tolist(), columns=COLS, npz_sha256=data.encode.sha(f)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=("sketchy_1", "sketchy_2"))
    p.add_argument("commit")
    args = p.parse_args()
    run(args.split, args.commit)
