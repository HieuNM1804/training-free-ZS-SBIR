"""Kaggle T4, with small 49 by 49 eigensystems on the host and numeric GPU cross-checks."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.contrast_query_constraint import study, direction
from tf_sbir import contrast_direction_law as measure
from tf_sbir.sketch_contrast_transport import axis

PLAN, COLS = direction.PLAN, direction.COLS
data, ar = study.data, study.ar


def host_law(gram, u, replay=False):
    vals, axes = np.linalg.eigh(gram.cpu().numpy())
    values = torch.as_tensor(vals, device=u.device).clamp_min(0.)
    axes = torch.as_tensor(axes, device=u.device)
    values = values/values.sum(-1, keepdim=True).clamp_min(1e-30)
    coef = (axes.transpose(-1, -2) @ u[:, None, :, None]).squeeze(-1).square()
    signs = measure.angular(values)
    error = (signs.sum(-1)-1.).abs().max()
    if replay:
        error = torch.maximum(error, (signs-measure.angular(values, 128)).abs().max())
    return ((signs*coef).sum(-1).mean(-1), (values*coef).sum(-1).mean(-1), error)


def evaluate(u, patches, keys, query, gain, shift, replay=False, evaluator=measure.law):
    """Stages from patch geometry to the actual CLS move, retaining the same spatial contrast."""
    patches = patches.double()-patches.double().mean(1, keepdim=True)
    keys = keys.double()-keys.double().mean(2, keepdim=True)
    q = query.double()
    scaled = q*gain.double()
    scaled = scaled-scaled.mean(-1, keepdim=True)
    def qgram(weights):
        return keys @ (weights @ weights.transpose(-1, -2)) @ keys.transpose(-1, -2)
    grams = ((patches @ patches.transpose(-1, -2))[:, None],
             keys @ keys.transpose(-1, -2), qgram(q), qgram(scaled))
    expected, ratios, errors = zip(*(evaluator(g, u.double(), replay) for g in grams), strict=True)
    logits = (keys @ torch.einsum("hrd,nd->nhr", q, shift.double()).unsqueeze(-1)).squeeze(-1)
    actual = ((logits*u[:, None]).sum(-1).square()/logits.square().sum(-1).clamp_min(1e-30)).mean(-1)
    return torch.stack((*expected, actual, *ratios), dim=-1), torch.stack(errors)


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
    inputs = (u, patches, keys, q, last.ln_1.weight, initial-current)
    actual, errors = evaluate(*inputs, replay, evaluator=host_law)
    diff = actual.new_zeros(1)
    if replay:
        ref = measure.analyze(*(x[:2] if i in (0, 1, 2, 5) else x for i, x in enumerate(inputs)))[0]
        diff = (ref-actual[:2]).abs().max().reshape(1)
        assert diff.item() < 1e-8
    return actual, torch.cat((errors, diff))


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
            if i%24 == 0:
                print(role, i, error.tolist(), flush=True)
        z = torch.cat(hist)
        assert torch.isfinite(z).all() and z.min() >= 0 and z.max() < 1.00001
        assert z.shape == (len(paths[role]), len(COLS))
        arrays[role] = z.cpu().numpy()
        stats[role] = arrays[role].mean(0, dtype=float).tolist()
        print(role, np.round(stats[role], 4), flush=True)
    assert not any(p.requires_grad or p.grad is not None for p in reader.visual.parameters())
    src = study.original.pilot.origin.previous.original.match(paths, ql, gl)
    arrays.update(query_index=np.arange(len(ql)), class_id=ql.numpy(), source_id=src.cpu().numpy())
    f = data.OUT/f"quadrature-{split}.npz"
    np.savez_compressed(f, **arrays)
    sources = {**study.sources(), **study.original.common.sources(Path(__file__), Path(measure.__file__), Path(direction.__file__))}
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
