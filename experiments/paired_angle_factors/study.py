"""Can changes in pair success be explained by changes in sketch separation alone?"""

import argparse
from pathlib import Path

import numpy as np
import torch

from experiments.cls_ranking_mechanism import study as prior
from tf_sbir import paired_angle_factors as model

ar, data = prior.ar, prior.data
BRANCH = "research/paired-angle-factors"
PLAN = ("Keep unit vectors. Reconstruct the two queries at a new half-angle in the same orthogonal "
        "frame. Check whether separation alone accounts for gains in both-correct and reverse "
        "outcomes after changing the query. Exchange the complementary orientation as a control. "
        "All analyses follow scoring and cannot provide query or photo descriptors.")
TAGS, EDGES = prior.TAGS, prior.EDGES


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
    arrays = dict(query_index=np.arange(n),class_id=ql.numpy(),source_id=src.cpu().numpy())
    print("angles", flush=True)
    results = model.analyze(features, src, ql.cuda(), EDGES)
    avg, counts = {}, {}
    for name, rows in results.items():
        sums = rows[:, :, 0].sum(0)
        counts[name] = sums.tolist()
        avg[name] = ((rows[:, :, :1]*rows[:, :, 1:]).sum(0)/sums[:, None]).tolist()
        arrays[name] = rows.cpu().numpy()
        print(name, np.round(avg[name], 6), flush=True)
    f = data.OUT / f"angles-{split}.npz"
    np.savez_compressed(f, **arrays)
    data.encode.write_json(f.with_suffix(".json"), dict(
        split=split, classes=classes, queries=n, photos=len(gl), coverage=coverage,
        device=torch.cuda.get_device_name(), seed=42, anchors=0, commit=commit, branch=BRANCH,
        sources=sources(), plan=PLAN, means=avg, counts=counts, error=float(peak), replay=replay,
        columns=model.METRICS, cross=model.CROSS, events=model.EVENTS, edges=EDGES,
        npz_sha256=data.encode.sha(f)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=("sketchy_1", "sketchy_2"))
    p.add_argument("commit")
    args = p.parse_args()
    run(args.split, args.commit)
