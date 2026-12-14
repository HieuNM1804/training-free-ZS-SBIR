"""Are common spatial weights sufficient for the observed class retrieval effects?"""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.last_query_specificity import study as old
from tf_sbir import head_map_sharing as model

data,pilot = old.data,old.pilot
BRANCH = "research/head-map-sharing"
PLAN = ("Remove the mass gate and separate within-image mean logit from deviations across heads. "
        "Swap deviations across native and initial query for the same image. Reassign conditionals "
        "to other value heads, compare mean probability, restore mass. No selection or score fusion.")


def sources():
    return {**old.sources(),**pilot.common.sources(Path(__file__).parents[2]/"tf_sbir/initial_query_controls.py"),**pilot.common.sources(Path(__file__),Path(model.__file__))}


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
    fixed = model.static(reader)
    error = (fixed[-1]-fixed[1]-fixed[2]-fixed[4]).abs().max()
    assert error<1e-4
    rows = refs+[paths["sketch"][i] for i in ids]+paths["photo"]
    y = torch.empty((len(model.KEYS),len(rows),512),device="cuda")
    stats = []
    start=0
    for i,b in enumerate(old.batches(rows)):
        q,seq = old.model.trace(reader,b)
        values,z = model.project(reader,q,seq,fixed)
        if i==0:
            original = old.model.project(reader,torch.stack((q[0],fixed[-1].expand_as(q[0]))),seq)
            torch.testing.assert_close(values[[0,8]],original,atol=5e-5,rtol=5e-5)
        y[:,start:start+len(b)] = values
        start+=len(b)
        stats.append(z.cpu())
        if i%96==0:
            print("features",start,flush=True)
    assert not any(p.requires_grad for p in reader.visual.parameters())
    stats = torch.cat(stats)
    assert start==len(rows) and torch.isfinite(y).all()
    assert torch.isfinite(stats).all()
    arrays = dict(class_id=ql[ids].numpy(),source_id=src[ids].cpu().numpy(),query_index=ids)
    for role,z in zip(("anchor","sketch","photo"),(stats[:4096],stats[4096:4096+n],stats[4096+n:])):
        arrays[role] = z.numpy()
    results = {}
    for k in range(len(model.KEYS)*2):
        idx,whiten = divmod(k,2)
        raw = y[idx]
        name = ("seen_" if whiten else "raw_")+model.KEYS[idx]
        x = raw[4096:]
        if whiten:
            m,white,_ = pilot.single_noun.geometry(raw[:4096].cpu())
            x = F.normalize((x-m)@white)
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
    f = data.OUT/f"heads-{split}.npz"
    np.savez_compressed(f,**arrays)
    data.encode.write_json(f.with_suffix(".json"),dict(split=split,classes=classes,coverage=coverage,
        seed=42,device=torch.cuda.get_device_name(),sources=sources(),branch=BRANCH,commit=commit,
        bank=digest,queries=len(ql),photos=len(gl),pilot=n,anchors=4096,plan=PLAN,stats=model.NAMES,
        closure=float(error),heads=12,conditions=model.KEYS,results=results,columns=("AP","P",*pilot.origin.SINGLES),
        npz_sha256=data.encode.sha(f)))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("split",choices=data.SPLITS)
    p.add_argument("commit")
    args=p.parse_args()
    run(args.split,args.commit)
