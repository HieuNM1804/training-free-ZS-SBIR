"""Test whether the sketch rank-one sensitivity coincides with a domain-specific energy gap."""

import argparse
from pathlib import Path

import numpy as np
import torch

from experiments.sketch_contrast_transport import study as base
from tf_sbir import contrast_energy as measure

PLAN = ("Without changing any image state, predict the initial spatial contrast captures a "
        "larger fraction of centered attention energy on sketches than on source photos. "
        "Compare all eight blocks. To distinguish inherited structure, subtract the fraction "
        "for self-only attention at the same input and test whether the domain gap persists. "
        "No transfer or scoring decisions.")
data, ar = base.data, base.ar


@torch.inference_mode()
def run(split, commit):
    data.setup()
    _, _, ql, gl, paths, classes, coverage = data.evaluate.load_split(data.base.CACHE, split)
    reader = ar.earlier.pilot.common.capture.reader()
    arrays, stats = {}, {}
    for role in ("sketch", "photo"):
        hist = []
        for i, pixels in enumerate(ar.earlier.batches(paths[role])):
            hist.append(measure.measure(reader, pixels))
            if i%96 == 0:
                print(role, i, flush=True)
        z = torch.cat(hist)
        assert torch.isfinite(z).all() and z.min() >= 0 and z.max() < 1.00001
        assert z.shape == (len(paths[role]), 8, len(measure.KEYS))
        arrays[role] = z.cpu().numpy()
        stats[role] = arrays[role].mean(0, dtype=float).tolist()
        print(role, np.round(stats[role], 4), flush=True)
    assert not any(p.requires_grad or p.grad is not None for p in reader.visual.parameters())
    src = base.original.pilot.origin.previous.original.match(paths, ql, gl)
    arrays.update(query_index=np.arange(len(ql)), class_id=ql.numpy(), source_id=src.cpu().numpy())
    f = data.OUT/f"energy-{split}.npz"
    np.savez_compressed(f, **arrays)
    sources = {**base.sources(), **base.original.common.sources(Path(__file__), Path(measure.__file__))}
    data.encode.write_json(f.with_suffix(".json"), dict(
        split=split, classes=classes, queries=len(ql), photos=len(gl), coverage=coverage, anchors=0, seed=42,
        device=torch.cuda.get_device_name(), commit=commit, branch=base.BRANCH, sources=sources, plan=PLAN,
        results=stats, columns=measure.KEYS, npz_sha256=data.encode.sha(f)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=("sketchy_1", "sketchy_2"))
    p.add_argument("commit")
    args = p.parse_args()
    run(args.split, args.commit)
