"""Quantify the origin of an input-independent CLS query's utility on both Sketchy pilot panels."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.last_query_specificity import study as old
from tf_sbir import initial_query_controls as model

data,pilot = old.data,old.pilot
BRANCH = "research/initial-query-controls"
PLAN = ("Factor the initial query into Q bias, final LayerNorm offset and initial CLS residual. "
        "Compare the fixed query to native and withheld reads with original K,V. "
        "Test head-wise sign, permutation, matched spread and mass, location reassignment, "
        "mass and conditional attention separately. Run with and without seen normalization. "
        "All contrasts diagnostic only. Do not select a depth, bias combination or temperature.")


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
            original = old.model.project(reader,q[:2],seq)
            torch.testing.assert_close(values[8:10],original,atol=5e-5,rtol=5e-5)
        y[:,start:start+len(b)] = values
        start+=len(b)
        stats.append(z.permute(1,0,2,3).cpu())
        if i%96==0:
            print("features",start,flush=True)
    assert not any(p.requires_grad for p in reader.visual.parameters())
    stats = torch.cat(stats)
    assert start==len(rows) and torch.isfinite(y).all()
    assert torch.isfinite(stats).all()
    arrays = dict(class_id=ql[ids].numpy(),source_id=src[ids].cpu().numpy(),query_index=ids)
    for role,z in zip(("anchor","sketch","photo"),(stats[:4096],stats[4096:4096+n],stats[4096+n:])):
        arrays[role] = z.double().mean(0).numpy()
    components = fixed[[4,2,1]].view(3,12,64).transpose(0,1)
    arrays["gram"] = (components @ components.transpose(-1,-2)).cpu().numpy()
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
    f = data.OUT/f"constant-{split}.npz"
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
