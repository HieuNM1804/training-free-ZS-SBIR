"""Does the interaction between spatial attention paths depend on which domain is encoded?"""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from experiments.photo_context_origin import study
from tf_sbir import spatial_attention_paths as control

model, codes, ar = study.model, study.codes, study.ar
BRANCH, data, origin = study.BRANCH, study.data, study.origin
PLAN = ("Predefine the two by two interaction of spatial deviations at direct and MLP inputs "
        "preserving image-specific means on both paths across all eight blocks. Primary: with "
        "the opposite image fully processed, expect stronger full-versus-mean within-class "
        "source gain for photo than sketch. Measure interactions and top-ten hits also with "
        "the opposite domain at input. Include category mAP under the same cosine. No tuning.")


def sources():
    return {**study.sources(), **ar.earlier.pilot.common.sources(Path(__file__), Path(control.__file__))}


@torch.inference_mode()
def run(split, commit):
    data.setup()
    _, _, ql, gl, paths, classes, coverage = data.evaluate.load_split(data.base.CACHE, split)
    reader = ar.earlier.pilot.common.capture.reader()
    grid = codes.PatchRelations(device="cuda")
    check = []
    def extract(role):
        hist = defaultdict(list)
        for i, pixels in enumerate(ar.earlier.batches(paths[role])):
            features, err = control.trace(reader, model.start(reader, pixels), grid, replay=i%96 == 0)
            for key, desc in features.items():
                hist[key].append(desc)
            check.append(err)
            if i%64 == 0:
                print(role, i, torch.stack(check).max().item(), flush=True)
        result = {key: torch.cat(val) for key, val in hist.items()}
        for v in result.values():
            assert len(v) == len(paths[role]) and torch.isfinite(v).all()
            assert (v.norm(dim=1)-1).abs().max() < 1e-5
        return result
    sketches, photos = extract("sketch"), extract("photo")
    peak = torch.stack(check).max().reshape(1)
    assert peak.max() < 1e-4
    assert not any(p.requires_grad or p.grad is not None for p in reader.visual.parameters())
    src = origin.previous.original.match(paths, ql, gl)
    arrays = dict(class_id=ql.numpy(), source_id=src.cpu().numpy(), query_index=np.arange(len(ql)))
    results = {}
    for k, h in [(k, h) for k in sketches for h in photos
                 if k in ("input", "full") or h in ("input", "full")]:
        key = k+"_"+h
        q, gallery = sketches[k], photos[h]
        stats, quality = [], []
        for i in range(0, len(q), 64):
            sl = slice(i, i+64)
            scores = q[sl] @ gallery.T
            quality.append(data.metric(scores, ql[sl], gl, split, canonical=i%4096 == 0))
            stats.append(origin.rows(scores, src[sl], ql[sl].cuda(), gl.cuda()))
        z = torch.cat(stats).cpu().numpy()
        ap = arrays[key+"_ap"] = torch.cat(quality).cpu().numpy()
        arrays[key+"_ranks"] = z[:, 4:6]
        arrays[key+"_margin"] = z[:, 0]-z[:, 1]
        arrays[key+"_win"] = z[:, 3]
        summary = results[key] = dict(ap_p=(100*ap.mean(0, dtype=float)).tolist(), means=z.mean(0, dtype=float).tolist(), source=int((z[:, 5]<11).sum()),
                                       within=int((z[:, 4]<11).sum()))
        print(key, np.round(summary["ap_p"], 4), summary["source"], summary["within"], np.round(summary["means"][3], 6), flush=True)
    f = data.OUT/f"domains-{split}.npz"
    np.savez_compressed(f, **arrays)
    data.encode.write_json(f.with_suffix(".json"), dict(
        split=split, classes=classes, queries=len(ql), photos=len(gl), coverage=coverage,
        device=torch.cuda.get_device_name(), seed=42, anchors=0, commit=commit, branch=BRANCH,
        sources=sources(), plan=PLAN, results=results, errors=peak.tolist(), columns=origin.SINGLES,
        npz_sha256=data.encode.sha(f)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=("sketchy_1", "sketchy_2"))
    p.add_argument("commit")
    args = p.parse_args()
    run(args.split, args.commit)
