"""Do earlier patch writes help because of individual feedback or a shared shift of CLS?"""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.conditional_patch_response import study as pilot
from experiments.paired_domain_geometry import probe
from tf_sbir import last_query_specificity as model
from tf_sbir.data import CLIP_MEAN,CLIP_STD,threaded_batches

data = pilot.data
BRANCH = "research/last-query-specificity"
PLAN = ("Compare full, mean and individual changes in the final query using fixed seen-photo query means. "
        "Hold the target-side key and value paths frozen. Include a common query, the input to block 11 "
        "and uniform attention. No lexical or gallery adaptation. No selection of a treatment for transfer.")


def sources():
    return {**pilot.sources(),**probe.sources(),**pilot.common.sources(Path(__file__),Path(model.__file__))}


def batches(rows):
    mu = torch.tensor(CLIP_MEAN,device="cuda")[:,None,None]
    sd = torch.tensor(CLIP_STD,device="cuda")[:,None,None]
    paths = data.encode.Pixels(pilot.reference.CACHE/"pixels",rows)
    for b in threaded_batches(paths,64,2,True):
        x = b.cuda(non_blocking=True).permute(0,3,1,2).contiguous().float()/255
        yield (x-mu)/sd


def features(refs,paths,ids):
    reader = pilot.common.capture.reader()
    totals = []
    for x in batches(refs):
        q,_ = model.trace(reader,x)
        totals.append(q[:2].cpu())
    center = torch.cat(totals,1).double().mean(1).float().cuda()
    assert len(refs)==4096 and torch.isfinite(center).all()
    rows = refs+paths["sketch"]+paths["photo"]
    keep = torch.ones(len(rows),device="cuda",dtype=torch.bool)
    keep[4096:4096+len(paths["sketch"])] = False
    keep[4096+ids] = True
    features,stats = [],[]
    start = 0
    for i,x in enumerate(batches(rows)):
        q,seq = model.trace(reader,x)
        probes,z = model.probes(q,center)
        y = model.project(reader,probes,seq)
        features.append(y[:,keep[start:start+len(x)]])
        stats.append(z)
        start+=len(x)
        if i%96==0:
            print("rows",start,flush=True)
    assert start==len(rows) and not any(p.requires_grad for p in reader.visual.parameters())
    return torch.cat(features,1),torch.cat(stats),center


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
    y,stats,center = features(refs,paths,ids)
    n=len(ids)
    assert y.shape==(len(model.KEYS),4096+n+len(gl),512)
    assert torch.isfinite(y).all() and torch.isfinite(stats).all()
    arrays=dict(class_id=ql.numpy(),source_id=src.cpu().numpy(),gallery_class=gl.numpy(),query_index=ids,
        sketch=stats[4096:4096+len(ql)].cpu().numpy(),photo=stats[4096+len(ql):].cpu().numpy(),
        anchors=stats[:4096].cpu().numpy())
    results = {}
    for key,raw in zip(model.KEYS,y,strict=True):
        mu,white,_ = pilot.single_noun.geometry(raw[:4096].cpu())
        x=F.normalize((raw[4096:]-mu)@white)
        out=[]
        for i in range(0,n,64):
            sl=slice(i,i+64)
            v=x[:n][sl] @ x[n:].T
            value=data.metric(v,ql[ids[sl]],gl,split,canonical=i==0)
            stats=pilot.origin.rows(v,src[ids[sl]],ql[ids[sl]].cuda(),gl.cuda()).cpu()
            out.append(torch.cat((value,stats),1))
        val=arrays[key]=torch.cat(out).numpy()
        results[key]=dict(ap_p=(100*val[:,:2].mean(0,dtype=float)).tolist(),
                          source=int((val[:,-2]<11).sum()),misses=int((val[:,1]==0).sum()))
        print(key,results[key],flush=True)
    f=data.OUT/f"specificity-{split}.npz"
    np.savez_compressed(f,**arrays)
    data.encode.write_json(f.with_suffix(".json"),dict(split=split,classes=classes,coverage=coverage,
        branch=BRANCH,commit=commit,device=torch.cuda.get_device_name(),seed=42,sources=sources(),
        bank=digest,queries=len(ql),photos=len(gl),pilot=n,anchors=4096,stats=model.STATS,
        center_norm=center.norm(dim=1).tolist(),center_shift=float((center[0]-center[1]).norm()),
        results=results,columns=("AP","P",*pilot.origin.SINGLES),plan=PLAN,npz_sha256=data.encode.sha(f)))


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split",choices=data.SPLITS)
    p.add_argument("commit")
    args = p.parse_args()
    run(args.split,args.commit)
