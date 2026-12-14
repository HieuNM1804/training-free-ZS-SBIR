"""Can the photo side of the 0 x 8 asymmetry arise without cross-patch communication?"""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from experiments.cls_redistribution_control import study as ar
from tf_sbir import photo_context_origin as model, patch_relation_retrieval as codes

data, origin = ar.data, ar.earlier.pilot.origin
BRANCH = "research/photo-context-origin"
PLAN = ("Fixed input-layer sketch representation against the photo residual stream to block 8. "
        "Separate direct writes from interventions disabling communication between sites. "
        "Predict that context is necessary to recover source ranks and that removing only CLS "
        "preserves the advantage over an isolated patch or MLP-only computation. Report all "
        "intermediate attention/MLP steps descriptively, no change of deployment depth or tuning.")


def sources():
    return {**ar.sources(), **ar.earlier.pilot.common.sources(Path(__file__), Path(model.__file__),
                                                              Path(codes.__file__))}


@torch.inference_mode()
def run(split, commit):
    data.setup()
    _, _, ql, gl, paths, classes, coverage = data.evaluate.load_split(data.base.CACHE, split)
    reader = ar.earlier.pilot.common.capture.reader()
    grid = codes.PatchRelations(device="cuda")
    q = torch.cat([codes.relation_code(model.start(reader, pixels)[1:].transpose(0, 1), grid)
                   for pixels in ar.earlier.batches(paths["sketch"])])
    hist = defaultdict(list)
    check = []
    print("queries", len(q), flush=True)
    for i, pixels in enumerate(ar.earlier.batches(paths["photo"])):
        features, err = model.capture(reader, model.start(reader, pixels), grid, replay=i%96 == 0)
        for key, desc in features.items():
            hist[key].append(desc)
        check.append(err)
        if i%64 == 0:
            print("features", i, torch.stack(check).amax(0).tolist(), flush=True)
    peak = torch.stack(check).amax(0)
    assert peak.max() < 1e-4 and torch.isfinite(q).all() and len(q) == len(ql)
    assert not any(p.requires_grad or p.grad is not None for p in reader.visual.parameters())
    src = origin.previous.original.match(paths, ql, gl)
    arrays = dict(class_id=ql.numpy(), source_id=src.cpu().numpy(), query_index=np.arange(len(ql)))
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
    f = data.OUT/f"context-{split}.npz"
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
