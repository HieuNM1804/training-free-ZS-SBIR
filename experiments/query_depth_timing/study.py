"""Measure content and layer-mean effects on the last patch read over the full CLS trajectory."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.last_query_specificity import study as previous
from tf_sbir import query_depth_timing as model

data,pilot = previous.data,previous.pilot
BRANCH = "research/query-depth-timing"
PLAN = ("Compare the individual versus fixed query at each of the 23 pre-final CLS states. "
        "Preserve all keys and values of the final attention, including the self key. "
        "Contrasts fixed in advance: final prior-block attention, MLP, both jointly, "
        "and the preceding block as a timing control. All layers reported, no selection.")
TIMES = ("input",)+tuple(f"{op}{i:02}" for i in range(1,12) for op in ("attention","mlp"))


def sources():
    return {**previous.sources(),**pilot.common.sources(Path(__file__),Path(model.__file__))}


@torch.inference_mode()
def run(split, commit):
    data.setup()
    mem,digest = pilot.common.capture.reference()
    _,_,ql,gl,paths,classes,coverage = data.evaluate.load_split(pilot.reference.CACHE,split)
    rows = data.evaluate.read(pilot.reference.CACHE/"seen/rows.json")
    assert data.encode.rows_digest(rows)==pilot.reference.bank.SEEN
    refs = [p for p in rows if p.split("/")[1]=="photo"]
    assert len(refs)==4096 and [pilot.reference.bank.row_id(p) for p in refs]==mem["ids"]
    ids = previous.probe.pilot(paths["sketch"])
    src = pilot.origin.previous.original.match(paths,ql,gl)
    n = len(ids)
    reader = pilot.common.capture.reader()
    centers = torch.zeros((len(TIMES),768),device="cuda",dtype=torch.float64)
    for batch in previous.batches(refs):
        states,_ = model.timed_queries(reader,batch)
        centers += states.double().sum(1)
    mean = (centers/len(refs)).float()
    rows = refs+[paths["sketch"][i] for i in ids]+paths["photo"]
    vectors = torch.empty((len(TIMES),2,len(rows),512),device="cuda")
    dist = []
    start = 0
    for i,batch in enumerate(previous.batches(rows)):
        q,seq = model.timed_queries(reader,batch)
        vectors[:,:,start:start+len(batch)] = model.scores(reader,q,seq,mean)
        dist.append((q-mean[:,None]).norm(dim=-1).T.cpu())
        start+=len(batch)
        if i%96==0:
            print("rows",start,flush=True)
    assert start==len(rows) and torch.isfinite(vectors).all()
    assert not any(p.requires_grad or p.grad is not None for p in reader.visual.parameters())
    dist = torch.cat(dist)
    assert dist[:,0].max()<1e-4
    arrays = dict(query_index=ids,class_id=ql[ids].numpy(),source_id=src[ids].cpu().numpy(),
        query_distance=dist[4096:4096+n].numpy(),photo_distance=dist[4096+n:].numpy(),
        anchor_rms=dist[:4096].double().square().mean(0).sqrt().numpy())
    results = {}
    for j,time in enumerate(TIMES):
        for k,tag in enumerate(("individual","mean")):
            x = vectors[j,k]
            mu,white,_ = pilot.single_noun.geometry(x[:4096].cpu())
            z = F.normalize((x[4096:]-mu)@white)
            all_rows = []
            for i in range(0,n,64):
                sl = slice(i,i+64)
                scores = z[:n][sl] @ z[n:].T
                ap = data.metric(scores,ql[ids[sl]],gl,split,canonical=i==0)
                diag = pilot.origin.rows(scores,src[ids[sl]],ql[ids[sl]].cuda(),gl.cuda())
                all_rows.append(torch.cat((ap,diag.cpu()),1))
            name = time+"_"+tag
            y = arrays[name]=torch.cat(all_rows).numpy()
            results[name] = dict(ap_p=(100*y[:,:2].mean(0,dtype=float)).tolist(),source=int((y[:,-2]<11).sum()),
                                 misses=int((y[:,1]==0).sum()))
            print(name,results[name],flush=True)
    f = data.OUT/f"timing-{split}.npz"
    np.savez_compressed(f,**arrays)
    data.encode.write_json(f.with_suffix(".json"),dict(split=split,classes=classes,coverage=coverage,
        seed=42,device=torch.cuda.get_device_name(),sources=sources(),branch=BRANCH,commit=commit,
        bank=digest,queries=len(ql),photos=len(gl),pilot=n,anchors=4096,plan=PLAN,times=TIMES,
        results=results,columns=("AP","P",*pilot.origin.SINGLES),npz_sha256=data.encode.sha(f)))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("split",choices=data.SPLITS)
    p.add_argument("commit")
    args=p.parse_args()
    run(args.split,args.commit)
