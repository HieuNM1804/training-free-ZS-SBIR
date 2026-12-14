"""Post-hoc comparison of original, score-space and ordinal geometries on identical decisions."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.paired_angle_factors import study as prior
from tf_sbir import ordinal_pair_geometry as model
from tf_sbir.text_visual_fusion import TextQuery

ar, data = prior.ar, prior.data
BRANCH = "research/ordinal-pair-geometry"
PLAN = ("Check if a separation explanation survives replacing unit embeddings by centered score "
        "profiles, then ordinal profiles in the official gallery or within a class. Directions and "
        "angles are diagnostics after scoring. Within-class pairs only. No altered decision, no tuning.")
TAGS = prior.TAGS
EDGES = prior.EDGES + (("b1", "joint"), ("word", "joint"))


def sources():
    return {**prior.sources(), **ar.earlier.pilot.common.sources(Path(__file__), Path(model.__file__))}


@torch.inference_mode()
def run(split,commit):
    data.setup()
    q,g,ql,gl,paths,classes,coverage = data.evaluate.load_split(data.base.CACHE,split)
    reader = ar.earlier.pilot.common.capture.reader()
    out,errors = [],[]
    for i,batch in enumerate(ar.earlier.batches(paths["sketch"]+paths["photo"])):
        _,seq = ar.earlier.model.trace(reader,batch)
        y,err = ar.model.outputs(reader,seq)
        out.append(y[[ar.model.KEYS.index(k) for k in TAGS]])
        errors.append(err)
        if i%96==0:
            print("features",i,flush=True)
    v = torch.cat(out,1)
    del out
    n = len(ql)
    peak = torch.stack(errors).max()
    assert torch.isfinite(v).all() and peak<1e-5
    assert not any(p.requires_grad or p.grad is not None for p in reader.visual.parameters())
    replay = float((v[0]-torch.cat((q["native"],g["native"]))).abs().max())
    assert replay<1e-4
    src = ar.earlier.pilot.origin.previous.original.match(paths,ql,gl)
    features = {name:(z[:n],z[n:]) for name,z in zip(TAGS,v,strict=True)}
    normal = lambda x: F.normalize(x.double(), dim=-1)
    features = {name: (normal(a), normal(b)) for name, (a, b) in features.items()}
    query = TextQuery(data.ROOT / "baselines/text601_k8_sum/constants.pt")
    words = data.word_banks()
    text = data.base.historical()(query, v[0, :n], 601, 30)
    features["b1"] = (normal(text), features["cls_original"][1])
    wp = (100*(v[0, :n] @ words["source"].T)).log_softmax(-1).exp().double()
    wg = (100*(v[0, n:] @ words["target"].T)).log_softmax(-1).exp().double()
    out = defaultdict(list)
    print("decisions", flush=True)
    labels, gallery = ql.cuda(), gl.cuda()
    for i in range(len(classes)):
        sl = torch.where(labels == i)[0]
        scores = {k: (a[sl] @ b.T, a[sl]) for k, (a, b) in features.items()}
        w = wp[sl] @ wg.T
        scores["word"] = w, None
        scores["joint"] = scores["b1"][0]*w, None
        measured = model.summarize(scores, src[sl], gallery == i, EDGES)
        for k, z in measured.items():
            out[k].append(z)
        print("class", i, len(sl), flush=True)
    arrays = {k: torch.stack(z).cpu().numpy() for k, z in out.items()}
    avg = {}
    for k, rows in arrays.items():
        assert np.isfinite(rows).all() and rows.shape[0] == len(classes) and (rows[:, 0] > 0).all()
        total = rows.sum(0)
        avg[k] = (total[1:]/total[0]).tolist()
        if len(k.split("__")) == 3:
            z = np.asarray(avg[k]).reshape(4, 3)
            print(k, np.round(50*(z[1]-z[0]+z[3]-z[2]), 5), flush=True)
    f = data.OUT / f"ordinal-{split}.npz"
    np.savez_compressed(f, **arrays)
    data.encode.write_json(f.with_suffix(".json"), dict(
        split=split, classes=classes, queries=n, photos=len(gl), coverage=coverage,
        device=torch.cuda.get_device_name(), seed=42, anchors=0, commit=commit, branch=BRANCH,
        sources=sources(), plan=PLAN, means=avg, error=float(peak), replay=replay,
        columns=prior.model.METRICS, cross=prior.model.CROSS, events=prior.model.EVENTS,
        modes=model.MODES, edges=EDGES, npz_sha256=data.encode.sha(f)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=("sketchy_1", "sketchy_2"))
    p.add_argument("commit")
    args = p.parse_args()
    run(args.split, args.commit)
