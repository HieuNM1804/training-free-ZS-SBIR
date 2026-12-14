"""Intervene on spatially shared attention messages at the MLP input of every original block."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from experiments.photo_context_origin import study
from tf_sbir import photo_mlp_broadcast as control

model, codes, ar = study.model, study.codes, study.ar
BRANCH, data, origin = study.BRANCH, study.data, study.origin
PLAN = ("On original photo prefixes compare the per-image mean of attention writes at the MLP "
        "input against no message and a frozen mean from the approved seen bank. Expect a "
        "positive aggregate within-class effect of the image-specific part. Split the per-image "
        "effect into numerator and denominator, reporting both orders averaged. Use a uniform "
        "shift just before the MLP to test nonlinear sufficiency. Report all blocks, no selection.")


def sources():
    return {**study.sources(), **ar.earlier.pilot.common.sources(Path(__file__), Path(control.__file__))}


@torch.inference_mode()
def run(split, commit):
    data.setup()
    _, _, ql, gl, paths, classes, coverage = data.evaluate.load_split(data.base.CACHE, split)
    reader = ar.earlier.pilot.common.capture.reader()
    grid = codes.PatchRelations(device="cuda")
    original = ar.primary
    raw, digest = original.common.capture.reference()
    bank = original.pilot.reference.bank
    rows = data.evaluate.read(original.pilot.reference.CACHE / "seen/rows.json")
    assert data.encode.rows_digest(rows) == bank.SEEN
    refs = [r for r in rows if r.split("/")[1] == "photo"]
    assert len(refs) == 4096 and [bank.row_id(p) for p in refs] == raw["ids"]
    fixed = torch.cat([control.collect(reader, model.start(reader, batch))
                       for batch in ar.earlier.batches(refs)], dim=1).double().mean(1).float()
    assert fixed.shape == (8, 768) and torch.isfinite(fixed).all()
    q = torch.cat([codes.relation_code(model.start(reader, pixels)[1:].transpose(0, 1), grid)
                   for pixels in ar.earlier.batches(paths["sketch"])])
    hist = defaultdict(list)
    check = []
    print("queries", len(q), flush=True)
    for i, pixels in enumerate(ar.earlier.batches(paths["photo"])):
        features, err = control.trace(reader, model.start(reader, pixels), grid, fixed, replay=i%96 == 0)
        for key, desc in features.items():
            hist[key].append(desc)
        check.append(err)
        if i%64 == 0:
            print("features", i, torch.stack(check).amax(0).tolist(), flush=True)
    peak = torch.stack(check).amax(0)
    assert peak.max() < 1e-4 and torch.isfinite(q).all() and len(q) == len(ql)
    assert not any(p.requires_grad or p.grad is not None for p in reader.visual.parameters())
    src = origin.previous.original.match(paths, ql, gl)
    arrays = dict(fixed=fixed.cpu().numpy(), class_id=ql.numpy(), source_id=src.cpu().numpy(), query_index=np.arange(len(ql)))
    results = {}
    for key in list(hist):
        gallery = torch.cat(hist.pop(key))
        assert torch.isfinite(gallery).all() and len(gallery) == len(gl)
        assert (gallery.norm(dim=1)-1).abs().max() < 1e-5
        stats = []
        for i in range(0, len(q), 256):
            sl = slice(i, i+256)
            scores = q[sl] @ gallery.T
            stats.append(origin.rows(scores, src[sl], ql[sl].cuda(), gl.cuda()))
        z = torch.cat(stats).cpu().numpy()
        arrays[key+"_ranks"] = z[:, 4:6]
        arrays[key+"_margin"] = z[:, 0]-z[:, 1]
        arrays[key+"_win"] = z[:, 3]
        summary = results[key] = dict(means=z.mean(0, dtype=float).tolist(), source=int((z[:, 5]<11).sum()),
                                       within=int((z[:, 4]<11).sum()))
        print(key, summary["source"], summary["within"], np.round(summary["means"][3], 6), flush=True)
    f = data.OUT/f"broadcast-{split}.npz"
    np.savez_compressed(f, **arrays)
    data.encode.write_json(f.with_suffix(".json"), dict(
        split=split, classes=classes, queries=len(ql), photos=len(gl), coverage=coverage,
        device=torch.cuda.get_device_name(), seed=42, anchors=len(refs), bank_sha256=digest, commit=commit, branch=BRANCH,
        sources=sources(), plan=PLAN, results=results, errors=peak.tolist(), columns=origin.SINGLES,
        npz_sha256=data.encode.sha(f)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=("sketchy_1", "sketchy_2"))
    p.add_argument("commit")
    args = p.parse_args()
    run(args.split, args.commit)
