"""Full-domain geometry and pilot ranking under self-value and patch-mass interventions."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from experiments.cls_redistribution_control import study as ar
from tf_sbir import redistribution_paths as model

data,earlier = ar.data,ar.earlier
BRANCH = "research/redistribution-paths"
PLAN = ("Explain the AR endpoint under two queries by crossing self-message suppression and "
        "restoration of full patch mass, with and without the final MLP. Keep V and output "
        "biases fixed. Compute domain and score geometry on all original rows after encoding. "
        "Rank the same pilot against the complete gallery. No method selection or tuning.")


def sources():
    return {**ar.sources(),**earlier.pilot.common.sources(Path(__file__),Path(model.__file__))}


def geometry(q,g):
    # Compute the shared-photo preference directly from moments without changing the descriptors.
    q,g = q.double(),g.double()
    a,b = q.mean(0),g.mean(0)
    z = g-b
    c = z.T @ z/len(g)
    total = (q*(q @ c)).sum(1).mean()
    shared = a @ c @ a
    return torch.stack((a.norm(),b.norm(),(a-b).norm(),a @ b,total,shared,shared/total))


@torch.inference_mode()
def run(split,commit):
    data.setup()
    _,_,ql,gl,paths,classes,coverage = data.evaluate.load_split(data.base.CACHE,split)
    reader = earlier.pilot.common.capture.reader()
    ids = earlier.probe.pilot(paths["sketch"])
    out,stats,errors = [],[],[]
    for i,batch in enumerate(earlier.batches(paths["sketch"]+paths["photo"])):
        _,seq = earlier.model.trace(reader,batch)
        y,u = model.decompose(reader,seq)
        if i%96==0:
            ref,_ = ar.model.outputs(reader,seq)
            err = (y[[0,6,8,14]]-ref[:4]).abs().max()
            errors.append(err)
            print("features",i,float(err),flush=True)
        out.append(y)
        stats.append(u.cpu())
    v = torch.cat(out,1)
    n = len(ql)
    peak = torch.stack(errors).max()
    assert torch.isfinite(v).all() and peak<1e-4
    assert not any(p.requires_grad or p.grad is not None for p in reader.visual.parameters())
    src = earlier.pilot.origin.previous.original.match(paths,ql,gl)
    diag = torch.cat(stats).numpy()
    arrays = dict(class_id=ql[ids].numpy(),query_index=ids,source_id=src[ids].cpu().numpy(),
                  sketch=diag[:n],photo=diag[n:])
    hist,results = defaultdict(list),{}
    for name,z in zip(model.KEYS,v,strict=True):
        rows=[]
        for i in range(0,len(ids),64):
            idx = ids[i:i+64]
            score = z[idx] @ z[n:].T
            ap = data.metric(score,ql[idx],gl,split,canonical=i==0)
            stat = earlier.pilot.origin.rows(score,src[idx],ql[idx].cuda(),gl.cuda()).cpu()
            rows.append(torch.cat((ap,stat),1))
        x = arrays[name] = torch.cat(rows).numpy()
        r = results[name] = ar.primary.summarize(x)
        r["geometry"] = geometry(z[:n],z[n:]).cpu().tolist()
        print(name,r["ap_p"],r["geometry"][-1],flush=True)
    f = data.OUT/f"path-{split}.npz"
    np.savez_compressed(f,**arrays)
    data.encode.write_json(f.with_suffix(".json"),dict(split=split,classes=classes,queries=n,photos=len(gl),
        coverage=coverage,device=torch.cuda.get_device_name(),seed=42,anchors=0,commit=commit,branch=BRANCH,
        sources=sources(),plan=PLAN,results=results,error=float(peak),pilot=len(ids),axes=model.AXES,
        stats=model.STATS,columns=("AP","P",*earlier.pilot.origin.SINGLES),npz_sha256=data.encode.sha(f)))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("split",choices=data.SPLITS)
    p.add_argument("commit")
    args=p.parse_args()
    run(args.split,args.commit)
