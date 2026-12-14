"""Can the final patch attention locate source-specific marks after removing class effects?"""

import argparse
from pathlib import Path

import numpy as np
import torch

from experiments.static_patch_read import study
from experiments.last_query_specificity import study as earlier
from tf_sbir import paired_patch_support as model

data = study.data
BRANCH = "research/paired-patch-support"
PLAN = ("After freezing retrieval, compare the spatial correspondence of 49 individual positions. "
        "Compare native and static attention with the paired sketch's pixel detail, signed first "
        "LayerNorm multiplier, other sketches and other photos of the same class. Include reversed "
        "side assignments, conditional attention averages and a translation-invariant key contrast. "
        "No map enters the existing score. All class/source grouping follows scoring.")


def sources():
    return {**study.sources(),**earlier.sources(),**study.common.sources(Path(__file__),Path(model.__file__))}


@torch.inference_mode()
def run(split,commit):
    data.setup()
    _,_,ql,gl,paths,classes,coverage = data.evaluate.load_split(data.base.CACHE,split)
    reader = study.common.capture.reader()
    filters = model.filters(reader)
    out = []
    for i,batch in enumerate(earlier.batches(paths["sketch"]+paths["photo"])):
        out.append(model.measure(reader,batch,filters))
        if i%96==0:
            print("features",i,flush=True)
    assert not any(p.requires_grad or p.grad is not None for p in reader.visual.parameters())
    maps = torch.cat(out)
    n = len(ql)
    assert maps.shape==(n+len(gl),len(model.MAPS),49) and torch.isfinite(maps).all()
    features = dict(zip(model.MAPS,maps.unbind(1),strict=True))
    src = study.pilot.origin.previous.original.match(paths,ql,gl)
    arrays = dict(class_id=ql.numpy(),query_index=np.arange(n),source_id=src.cpu().numpy())
    results = {}
    for left,right in model.PAIRS:
        q,g = features[left][:n],features[right][n:]
        tag = left+"__"+right
        summary = []
        for i in range(0,n,256):
            sl = slice(i,i+256)
            scores = q[sl] @ g.T
            summary.append(study.pilot.origin.rows(scores,src[sl],ql[sl].cuda(),gl.cuda()))
        z = arrays[tag] = torch.cat(summary).cpu().numpy()
        results[tag] = dict(means=z.mean(0,dtype=float).tolist(),full=int((z[:,5]<11).sum()),
                            within=int((z[:,4]<11).sum()))
        print(tag,np.round(results[tag]["means"][:4],4),results[tag]["full"],flush=True)
    for role,z in (("sketch",maps[:n]),("photo",maps[n:])):
        arrays[role] = (z.double().transpose(0,1).flatten(1) @ z.double().transpose(0,1).flatten(1).T/len(z)).cpu().numpy()
    f = data.OUT/f"support-{split}.npz"
    np.savez_compressed(f,**arrays)
    data.encode.write_json(f.with_suffix(".json"),dict(seed=42,device=torch.cuda.get_device_name(),
        plan=PLAN,split=split,queries=n,photos=len(gl),coverage=coverage,classes=classes,anchors=0,
        sources=sources(),commit=commit,branch=BRANCH,results=results,maps=model.MAPS,
        columns=study.pilot.origin.SINGLES,npz_sha256=data.encode.sha(f)))


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split",choices=data.SPLITS)
    p.add_argument("commit")
    args=p.parse_args()
    run(args.split,args.commit)
