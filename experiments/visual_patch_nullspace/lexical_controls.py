"""Check whether an invariant patch intervention changes word identity or only confidence."""

import argparse
from collections import defaultdict
from pathlib import Path
import re
import time

import numpy as np
import torch

from experiments.lexical_rank_calibration import transport
from experiments.visual_patch_nullspace import common as shared, study
from tf_sbir import lexical_rank_calibration as calibration

data=shared.data


def alternatives(original, updated):
    diff=updated.clamp_min(1e-35).log()-original.clamp_min(1e-35).log()
    misplaced=(original.clamp_min(1e-35).log()+diff.roll(301,1)).softmax(1)
    return {"actual":updated,"identity":transport.confidence(original,updated,"identity"),
            "confidence":transport.confidence(original,updated,"confidence"),"entropy":calibration.equal_entropy(original,updated),
            "wrong_entropy":calibration.equal_entropy(misplaced,updated)}


def redraw_target(paths, probabilities):
    lookup={}
    groups=[]
    for name in paths:
        p=Path(name);key=(p.parent.name,re.sub(r"-[0-9]+$","",p.stem))
        groups.append(lookup.setdefault(key,len(lookup)))
    ids=torch.tensor(groups,device=probabilities.device)
    total=torch.zeros((len(lookup),probabilities.shape[1]),dtype=torch.float64,device=ids.device)
    total.index_add_(0,ids,probabilities.double())
    count=torch.bincount(ids)[ids]-1
    return ((total[ids]-probabilities.double())/count.clamp_min(1)[:,None]).float(),count>0


@torch.inference_mode()
def run(split):
    data.setup()
    start=time.monotonic()
    lock=data.evaluate.read(data.OUT/"shortlist.json")
    assert lock["sources"]==study.sources()
    primary=lock["primary"];side,d,route,frame=primary.split("/");key=(d,route,frame)
    q,g,ql,gl,paths,cls,coverage,idx,meta,err,cov=shared.prepare(split,"full")
    r=shared.Readout(meta)
    qf,_,qr=study.tables(q,"source",[primary],r,set())
    gf,_,gr=study.tables(g,"target",[primary],r,set())
    q1=qf[key] if side in ("both","query") else q["lex"]
    g1=gf[key] if side in ("both","photo") else g["lex"]
    qa=alternatives(q["lex"],q1);ga=alternatives(g["lex"],g1)
    specs={"observed":(q["lex"],g["lex"])}
    for n in qa:
        specs["both/"+n]=(qa[n],ga[n])
        if n in ("actual","identity","confidence"):
            specs["query/"+n]=(qa[n],g["lex"])
            specs["photo/"+n]=(q["lex"],ga[n])
    hist=defaultdict(list)
    for i in range(0,len(ql),64):
        sl=slice(i,i+64);_,geom=shared.base_scores(q,g,cov,sl,len(ql))
        for n,(a,b) in specs.items():
            hist[n].append(data.metric((a[sl]@b.T)*geom,ql[sl],gl,split,canonical=i%4096==0))
        if i%4096==0:print(split,i,flush=True)
    # Independent external targets are assembled after the last gallery ranking.
    source,_,_=data.source_photos(paths,g["p"])
    peer,valid=redraw_target(paths["sketch"],q["lex"])
    extra={"peer_valid":valid.cpu().numpy()};summaries={}
    for n,p in {"observed":q["lex"],**qa}.items():
        for target,t,keep in (("photo",source,torch.ones_like(valid)),("redraw",peer,valid)):
            rank=1+(p>p.gather(1,t.argmax(1,keepdim=True))).sum(1)
            vals=torch.stack((-(t*p.clamp_min(1e-35).log()).sum(1),(rank==1).float(),rank.float()),1)
            name=target+"/"+n
            extra["forecast/"+name]=vals.cpu().numpy()
            summaries[name]=vals[keep].double().mean(0).tolist()
    arr={n:torch.cat(v).numpy()[:,0] for n,v in hist.items()}
    ci={n:data.base.ci(arr["both/actual"],arr[n],ql.numpy()) for n in
        ("observed","both/identity","both/confidence","both/entropy","both/wrong_entropy")}
    data.save("lexical-controls",split,hist,ql,gl,idx,cls,coverage,meta,
              {**study.sources(),**shared.sources(Path(__file__),Path(transport.__file__),Path(calibration.__file__))},
              {"primary":primary,"forecast_means":summaries,"forecast_columns":["cross_entropy","donor_top1","donor_rank"],
               "redraw_queries":int(valid.sum()),"query_invariance":qr,"gallery_invariance":gr,"paired_95ci":ci,
               "seconds":time.monotonic()-start,"b1_replay_error":err},extra)


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--split",choices=data.SPLITS,required=True)
    run(parser.parse_args().split)
