"""Are spherical excesses image-specific or common across the checkpoint?"""

import argparse
from pathlib import Path

import numpy as np
import torch

from experiments.contrast_query_constraint import study
from tf_sbir import contrast_reference_direction as measure

PLAN = ("Replace the realized CLS shift with each of the same 4,096 seen-photo shifts on every "
        "image, average the per-head ratios, and also test the mean shift. Primary comparison: "
        "does the sketch-minus-source gap still exceed the donor gap? Control for the common "
        "direction by removing the mean shift from everyone. This is a diagnostic of the "
        "projection, not resampling, retrieval, calibration or score selection.")
COLS = measure.COLS
data, ar = study.data, study.ar


@torch.inference_mode()
def run(split, commit):
    data.setup()
    _, _, ql, gl, paths, classes, coverage = data.evaluate.load_split(data.base.CACHE, split)
    reader = ar.earlier.pilot.common.capture.reader()
    reference = study.original.pilot.reference
    raw, digest = study.original.common.capture.reference()
    rows = data.evaluate.read(reference.CACHE / "seen/rows.json")
    assert data.encode.rows_digest(rows) == reference.bank.SEEN
    refs = [r for r in rows if r.split("/")[1] == "photo"]
    assert len(refs) == 4096 and [reference.bank.row_id(p) for p in refs] == raw["ids"]
    shifts = []
    for pixels in ar.earlier.batches(refs):
        _, _, start, end = measure.components(reader, pixels)
        shifts.append(start-end)
    bank = torch.cat(shifts)
    arrays, stats, errors = {}, {}, []
    for role in ("sketch", "photo"):
        hist = []
        for i, pixels in enumerate(ar.earlier.batches(paths[role])):
            args = measure.components(reader, pixels)
            v = measure.fraction(*args, bank)
            if i%96 == 0:
                exact = measure.fraction(*(x[:2].double() for x in args), bank.double(), chunk=512)
                error = (exact-v[:2]).abs().amax(0)
                errors.append(error)
                print(role, i, error.tolist(), flush=True)
            hist.append(v)
        z = torch.cat(hist)
        assert torch.isfinite(z).all() and z[:, :8].min() >= 0 and z[:, :8].max() < 1.00001
        assert z.shape == (len(paths[role]), len(COLS))
        arrays[role] = z.cpu().numpy()
        stats[role] = arrays[role].mean(0, dtype=float).tolist()
        print(role, np.round(stats[role], 4), flush=True)
    assert not any(p.requires_grad or p.grad is not None for p in reader.visual.parameters())
    src = study.original.pilot.origin.previous.original.match(paths, ql, gl)
    arrays.update(query_index=np.arange(len(ql)), class_id=ql.numpy(), source_id=src.cpu().numpy())
    f = data.OUT/f"reference-{split}.npz"
    np.savez_compressed(f, **arrays)
    sources = {**study.sources(), **study.original.common.sources(Path(__file__), Path(measure.__file__))}
    data.encode.write_json(f.with_suffix(".json"), dict(
        split=split, classes=classes, queries=len(ql), photos=len(gl), coverage=coverage, anchors=len(refs), bank=digest, seed=42,
        device=torch.cuda.get_device_name(), commit=commit, branch=study.BRANCH, sources=sources, plan=PLAN,
        results=stats, errors=torch.stack(errors).amax(0).tolist(), columns=COLS, npz_sha256=data.encode.sha(f)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=("sketchy_1", "sketchy_2"))
    p.add_argument("commit")
    args = p.parse_args()
    run(args.split, args.commit)
