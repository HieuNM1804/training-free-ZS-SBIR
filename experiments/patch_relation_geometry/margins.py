"""Separate layout shared across drawings from drawing-specific rank changes.

Every label-conditioned calculation here is a post-hoc diagnostic.
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from experiments.patch_relation_geometry import cross, study
from experiments.query_cue_dependence import crossover


data = study.data
COLUMNS = ("ap", "precision", "within_source_rank", "all_source_rank", "same_class_preference",
           "class_vs_false", "source_vs_false", "source_part_of_ap")


def sources():
    return {**cross.sources(), **study.original.capture.common.sources(Path(__file__), Path(crossover.__file__))}


def tally(base, factor, src, ql, gl, split):
    n = len(ql)
    rows = []
    limits = (200, 200) if split == "sketchy_2" else (len(gl), 100)
    # Use official CPU topk, including the original transform and float32 rounding.
    for i in range(0, n, 96):
        sl = slice(i, i+96)
        x = (base[sl] * factor[sl]).cpu()
        k, p = limits
        val = ((x+1)*.5).clamp(min=torch.finfo(x.dtype).eps, max=1.)
        order = val.topk(x.size(1), dim=1, sorted=True).indices
        ix = order[:, :k] if split != "sketchy_2" else val.topk(k, dim=1, sorted=True).indices
        y = gl[ix] == ql[sl, None]
        denom = y.sum(1, keepdim=True).clamp_min(1)
        mass = y.cumsum(1) * y / torch.arange(1, k+1).float()
        ap = mass.sum(1)/denom[:, 0]
        prec = (gl[val.topk(p, dim=1).indices] == ql[sl, None]).float().mean(1)
        own_ap = ((ix == src[sl, None])*mass).sum(1)/denom[:, 0]
        if i % 3072 == 0:
            official = data.evaluate.evaluate_batch(list(zip(x, ql[sl], strict=True)), gl,
                                                     200 if split == "sketchy_2" else 0, p)
            assert (official-torch.stack((ap, prec), 1)).abs().max() < 1e-6
        # Source diagnostics use unrounded similarities and half credit for ties.
        hit = x.gather(1, src[sl, None])
        same = gl[None] == ql[sl, None]
        loss = (x > hit).float() + .5*(x == hit).float()
        same_loss = (loss*same).sum(1) - .5
        within = same_loss+1
        total = loss.sum(1)+.5
        row = 1-same_loss/(same.sum(1)-1)
        other_mean = ((x*same).sum(1)-hit[:, 0])/(same.sum(1)-1)
        false_mean = (x*~same).sum(1)/(~same).sum(1)
        rows.append(torch.stack([ap, prec, within, total, row, other_mean-false_mean,
                                 hit[:, 0]-false_mean, own_ap], 1))
    return torch.cat(rows).numpy()


@torch.inference_mode()
def run(split, commit):
    data.setup()
    q, g, cov, src, ql, gl, paths, cls, coverage, idx, meta, err, replay = cross.inputs(split)
    joint = study.load(paths["sketch"]+paths["photo"], split)["joint"]
    n = len(ql)
    original = torch.cat([cross.similarities(q, g, cov, slice(i, i+128))["local"] for i in range(0, n, 128)])
    factor = torch.cat([cross.score_pair(joint, n, slice(i, i+128)) for i in range(0, n, 128)])
    # Only after these two fixed score matrices are built do we use the class or source IDs.
    perms, _ = crossover.make_assignments(paths["sketch"], ql.numpy(), 0)
    ids = src.cpu()
    path = data.OUT/f"cross-{split}.json"
    prior = data.evaluate.read(path)
    assert prior["sources"] == cross.sources() and prior["npz_sha256"] == data.encode.sha(path.with_suffix(".npz"))
    arrays = dict(class_id=ql.numpy(), query_index=idx, source_id=ids.numpy())
    summary = {}
    with np.load(path.with_suffix(".npz")) as earlier:
        for tag, order in {"original": None, "own": np.arange(n), **perms}.items():
            k = torch.tensor(order, device=original.device) if order is not None else None
            t = factor[k] if k is not None else torch.ones_like(factor)
            vals = tally(original, t, ids, ql, gl, split)
            if tag in ("own", "original"):
                old = "local_joint" if tag == "own" else "local_original"
                np.testing.assert_allclose(vals[:, :2], earlier[old], rtol=0, atol=1e-6)
                np.testing.assert_array_equal(vals[:, 2], earlier[old+"_single"][:, 3])
            else:
                arrays[tag+"_perm"] = order
            arrays[tag] = vals
            summary[tag] = {"metrics": vals.mean(0, dtype=float).tolist(),
                            "within10": int((vals[:, 2] < 11).sum()), "all10": int((vals[:, 3] < 11).sum())}
            print(tag, summary[tag], flush=True)
            del t
    output = data.OUT/f"margins-{split}.npz"
    np.savez_compressed(output, **arrays)
    data.encode.write_json(output.with_suffix(".json"), dict(split=split, classes=cls, coverage=coverage,
        sources=sources(), results=summary, bank=meta["bank_sha256"], queries=n, photos=len(gl),
        columns=COLUMNS, b1_error=err, replay=replay, device=torch.cuda.get_device_name(), label_diagnostic=True,
        branch="research/patch-relation-geometry", commit=commit, npz_sha256=data.encode.sha(output),
        reference=data.encode.sha(path), permutation_seed=42, repeat=0))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=data.SPLITS)
    p.add_argument("commit")
    args = p.parse_args()
    run(args.split, args.commit)
