"""Quantify query changes at fixed self-key on all images. Score the earlier visual pilot."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.conditional_patch_response import study as pilot
from experiments.paired_domain_geometry import probe
from tf_sbir import last_query_geometry as model
from tf_sbir.data import CLIP_MEAN,CLIP_STD,threaded_batches

data = pilot.data
BRANCH = "research/last-query-geometry"
PLAN = ("Separate attention mass, sharpness and direction after removing the previous patch read "
        "from the last CLS query. Hold all keys and values fixed. Test if spatial effects reduce "
        "to sharpness. Equal weighting over every ordering of the three changes. No model selection.")


def sources():
    return {**pilot.sources(), **probe.sources(), **pilot.common.sources(Path(__file__),Path(model.__file__))}


def features(paths, keep):
    reader = pilot.common.capture.reader()
    rows = data.encode.Pixels(pilot.reference.CACHE/"pixels",paths)
    mu = torch.tensor(CLIP_MEAN,device="cuda")[:,None,None]
    sd = torch.tensor(CLIP_STD,device="cuda")[:,None,None]
    store,columns = [],[]
    start,peak = 0,torch.zeros(2,device="cuda")
    for i,b in enumerate(threaded_batches(rows,64,2,True)):
        x = b.cuda(non_blocking=True).permute(0,3,1,2).contiguous().float() / 255
        y,r,err = model.forward(reader,(x-mu)/sd)
        peak = torch.maximum(peak,err)
        store.append(y[:,keep[start:start+len(b)]])
        columns.append(r)
        start += len(b)
        if i%128==0:
            print("features",start,peak.tolist(),flush=True)
    assert not any(p.requires_grad or p.grad is not None for p in reader.visual.parameters())
    assert start==len(paths) and peak.max()<1e-4
    return torch.cat(store,1),torch.cat(columns),peak.tolist()


@torch.inference_mode()
def run(split,commit):
    data.setup()
    mem,digest = pilot.common.capture.reference()
    _,_,ql,gl,paths,classes,coverage = data.evaluate.load_split(pilot.reference.CACHE,split)
    rows = data.evaluate.read(pilot.reference.CACHE/"seen/rows.json")
    assert data.encode.rows_digest(rows)==pilot.reference.bank.SEEN
    refs = [p for p in rows if p.split("/")[1]=="photo"]
    assert len(refs)==4096 and [pilot.reference.bank.row_id(p) for p in refs]==mem["ids"]
    ids = probe.pilot(paths["sketch"])
    src = pilot.origin.previous.original.match(paths,ql,gl)
    all_rows = refs + paths["sketch"] + paths["photo"]
    keep = torch.ones(len(all_rows),dtype=torch.bool,device="cuda")
    keep[4096:4096+len(ql)] = False
    keep[4096+ids] = True
    v,stats,peak = features(all_rows,keep)
    assert torch.isfinite(v).all() and torch.isfinite(stats).all()
    n = len(ids)
    assert v.shape == (8,4096+n+len(gl),512)
    arrays = dict(query_index=ids, class_id=ql.numpy(), source_id=src.cpu().numpy(), gallery_class=gl.numpy(),
                  sketch=stats[4096:4096+len(ql)].cpu().numpy(), photo=stats[4096+len(ql):].cpu().numpy())
    results = {}
    for row, (mask,z) in enumerate(zip(model.MASKS,v,strict=True)):
        mu,white,_ = pilot.single_noun.geometry(z[:4096].cpu())
        x = F.normalize((z[4096:]-mu) @ white)
        tag = "m%d_s%d_r%d" % mask
        hist = []
        for i in range(0,n,64):
            sl = slice(i,i+64)
            score = x[:n][sl] @ x[n:].T
            values = data.metric(score,ql[ids[sl]],gl,split,canonical=i==0)
            diag = pilot.origin.rows(score,src[ids[sl]],ql[ids[sl]].cuda(),gl.cuda()).cpu()
            hist.append(torch.cat((values,diag),1))
        y = arrays[tag] = torch.cat(hist).numpy()
        results[tag] = dict(ap_p=(100*y[:,:2].mean(0,dtype=float)).tolist(),
                            misses=int((y[:,1]==0).sum()),source=int((y[:,-2]<11).sum()))
        print(tag,results[tag],flush=True)
    f = data.OUT/f"geometry-{split}.npz"
    np.savez_compressed(f,**arrays)
    data.encode.write_json(f.with_suffix(".json"),dict(split=split,device=torch.cuda.get_device_name(),
        classes=classes,queries=len(ql),photos=len(gl),anchors=4096,bank=digest,coverage=coverage,seed=42,
        plan=PLAN,branch=BRANCH,commit=commit,sources=sources(),pilot=n,stats=model.COLUMNS,errors=peak,
        results=results,columns=("AP","P",*pilot.origin.SINGLES),npz_sha256=data.encode.sha(f)))


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split",choices=data.SPLITS)
    p.add_argument("commit")
    args = p.parse_args()
    run(args.split,args.commit)
