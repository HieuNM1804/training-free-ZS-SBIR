"""Controlled radial contraction and equal-angle direction changes at the final CLS query."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.last_query_specificity import study as old
from tf_sbir import centered_query_controls as model

data,pilot = old.data,old.pilot
BRANCH = "research/centered-query-controls"
PLAN = ("Measure the gain from contraction to the seen mean. Test if using the actual radius beats "
        "a ratio set by the seen second moment. Separate the two means, radius and direction over "
        "all orders and compare against matched angular controls. Visual comparison only. No selection.")


def sources():
    return {**old.sources(),**pilot.common.sources(Path(__file__),Path(model.__file__))}


@torch.inference_mode()
def run(split,commit):
    data.setup()
    mem,digest = pilot.common.capture.reference()
    _,_,ql,gl,paths,classes,coverage = data.evaluate.load_split(pilot.reference.CACHE,split)
    rows = data.evaluate.read(pilot.reference.CACHE/"seen/rows.json")
    assert data.encode.rows_digest(rows)==pilot.reference.bank.SEEN
    refs = [p for p in rows if p.split("/")[1]=="photo"]
    assert len(refs)==4096 and [pilot.reference.bank.row_id(p) for p in refs]==mem["ids"]
    ids = old.probe.pilot(paths["sketch"])
    src = pilot.origin.previous.original.match(paths,ql,gl)
    n=len(ids)
    reader = pilot.common.capture.reader()
    ref = torch.cat([old.model.trace(reader,b)[0][:2] for b in old.batches(refs)],1).double()
    mu = ref.mean(1)
    energy = (ref-mu[:,None]).square().sum(2).mean(1)
    ratio = (energy[1]/energy[0]).sqrt().float()
    center = mu.float()
    rows = refs+[paths["sketch"][i] for i in ids]+paths["photo"]
    y = torch.empty((len(model.KEYS),len(rows),512),device="cuda")
    stats = []
    start=0
    for i,b in enumerate(old.batches(rows)):
        q,seq = old.model.trace(reader,b)
        variants,z = model.route(q,center,ratio)
        y[:,start:start+len(b)] = old.model.project(reader,variants,seq)
        start+=len(b)
        stats.append(z.cpu())
        if i%96==0:
            print("features",start,flush=True)
    assert not any(p.requires_grad for p in reader.visual.parameters())
    stats = torch.cat(stats)
    assert start==len(rows) and torch.isfinite(y).all()
    assert stats[:,3:].max()<1e-4,stats[:,3:].amax(0)
    arrays = dict(class_id=ql[ids].numpy(),source_id=src[ids].cpu().numpy(),query_index=ids,stats=stats.numpy())
    results = {}
    for name,raw in zip(model.KEYS,y,strict=True):
        m,white,_ = pilot.single_noun.geometry(raw[:4096].cpu())
        x = F.normalize((raw[4096:]-m)@white)
        parts=[]
        for i in range(0,n,64):
            sl=slice(i,i+64)
            scores=x[:n][sl] @ x[n:].T
            ap=data.metric(scores,ql[ids[sl]],gl,split,canonical=i==0)
            diag=pilot.origin.rows(scores,src[ids[sl]],ql[ids[sl]].cuda(),gl.cuda())
            parts.append(torch.cat((ap,diag.cpu()),1))
        z = arrays[name] = torch.cat(parts).numpy()
        results[name] = dict(ap_p=(100*z[:,:2].mean(0,dtype=float)).tolist(),
                             source=int((z[:,-2]<11).sum()),misses=int((z[:,1]==0).sum()))
        print(name,results[name],flush=True)
    f = data.OUT/f"radius-{split}.npz"
    np.savez_compressed(f,**arrays)
    data.encode.write_json(f.with_suffix(".json"),dict(split=split,classes=classes,coverage=coverage,
        seed=42,device=torch.cuda.get_device_name(),sources=sources(),branch=BRANCH,commit=commit,
        bank=digest,queries=len(ql),photos=len(gl),pilot=n,anchors=4096,plan=PLAN,stats=model.COLUMNS,
        moments=energy.tolist(),ratio=float(ratio),results=results,columns=("AP","P",*pilot.origin.SINGLES),
        npz_sha256=data.encode.sha(f)))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("split",choices=data.SPLITS)
    p.add_argument("commit")
    args=p.parse_args()
    run(args.split,args.commit)
