"""Test which part of naming agreement promotes unrelated photos above the best positive."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from experiments.patch_relation_geometry import cross
from tf_sbir import lexical_rank_decomposition as model

data=cross.data
BRANCH="research/lexical-rank-decomposition"
METRICS=("false_above","top_correct","best_positive","kth_wrong","wrong_max")
LOGS=("log_geometry","linear","competition","alternatives")


def sources():
    return {**cross.sources(),**cross.common.sources(Path(__file__),Path(model.__file__))}


def measure(scores,correct,k):
    best,idx=scores.masked_fill(~correct,-torch.inf).max(1)
    bad=scores.masked_fill(correct,-torch.inf).topk(k,1)
    false_above=((scores>best[:,None])&~correct).sum(1)
    hits=correct.gather(1,scores.topk(k,1).indices).sum(1)
    return torch.stack([false_above,hits,idx,bad.indices[:,-1],bad.indices[:,0]],1)


def contrast(scores,positions):
    best=positions[:,2:3]
    bad=positions[:,3:4]
    def delta(v):
        t=v.expand_as(scores[0])
        return (t.gather(1,best)-t.gather(1,bad))[:,0]
    return torch.stack([delta(v) for v in scores],1)


def compare(geom,p,y,correct,k):
    linear,cost,alternate,overlap=model.split(p,y)
    parts=(linear,cost,alternate)
    error=model.verify(p,y,*parts,overlap)
    assert error.max()<1e-7,error
    logs=(geom.double().abs().clamp_min(1e-300).log(),*parts)
    ranks=[]
    for mask,scores in model.coalitions(geom,parts):
        assert torch.isfinite(scores).all()
        ranks.append(measure(scores,correct,k))
    r=torch.stack(ranks,1)
    # The direct endpoint uses the original unmodified floating-point word overlap.
    target=measure(geom.double()*(p@y.T).double(),correct,k)
    fixed=[]
    for choice in (r[:,0],r[:,7]):
        pos=geom.gather(1,choice[:,2:4]).gt(0).all(1)
        fixed.append(torch.cat([contrast(logs,choice),pos.double()[:,None]],1))
    return r.int(),target.int(),torch.stack(fixed,1),error


@torch.inference_mode()
def run(split,commit):
    data.setup()
    q,g,cov,src,ql,gl,paths,classes,coverage,idx,meta,err,replay=cross.inputs(split)
    n=len(ql)
    words=data.word_banks()
    qa=(100*(q["u"]@words["source"].T)).softmax(1)
    ga=(100*(g["u"]@words["target"].T)).softmax(1)
    k=200 if split=="sketchy_2" else 100
    arrays={"query_index":idx,"class_id":ql.numpy(),"gallery_class":gl.numpy()}
    report={}
    for name,a,b in (("plain",qa,ga),("local",q["lex"],g["lex"])):
        hist=defaultdict(list)
        worst=torch.zeros(4,dtype=torch.double)
        for i in range(0,n,128):
            sl=slice(i,i+128)
            if name=="plain":
                geom=q["text"][sl]@g["u"].T
            else:
                t,v,w,like=cross.common.similarities(q,g,cov,sl)
                geom=((t+v)/2)*like
            correct=ql[sl].cuda()[:,None]==gl.cuda()[None]
            ranks,target,fixed,check=compare(geom,a[sl],b,correct,k)
            worst=torch.maximum(worst,check.cpu())
            hist["ranks"].append(ranks.cpu())
            hist["target"].append(target.cpu())
            hist["fixed"].append(fixed.cpu())
            if i%4096==0:
                print(name,i,worst.tolist(),flush=True)
        z={j:torch.cat(v).numpy() for j,v in hist.items()}
        arrays.update({name+"_"+j:v for j,v in z.items()})
        fail=z["ranks"][:,:,0]>=k
        actual=z["target"][:,0]>=k
        report[name]=dict(missed=fail.sum(0).tolist(),actual=int(actual.sum()),
           agreement_flips=int((actual!=fail[:,7]).sum()),hits=z["ranks"][:,:,1].mean(0).tolist(),
           positive=(z["fixed"][:,:,-1]>0).sum(0).tolist(),check=worst.tolist(),
           query_zeros=int((a==0).sum()),photo_zeros=int((b==0).sum()))
        print(name,report[name],flush=True)
    out=data.OUT/f"factors-{split}.npz"
    np.savez_compressed(out,**arrays)
    data.encode.write_json(out.with_suffix(".json"),dict(split=split,classes=classes,coverage=coverage,
        queries=n,photos=len(gl),k=k,results=report,device=torch.cuda.get_device_name(),seed=42,
        sources=sources(),branch=BRANCH,commit=commit,npz_sha256=data.encode.sha(out),replay=replay,
        bank=meta["bank_sha256"],b1_error=err,label_diagnostic=True,terms=model.TERMS,columns=METRICS,
        fixed_columns=(*LOGS,"positive"),proposal="Classify failures by the smallest set of factors required to push at least k wrong photos above the strongest true photo."))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("split",choices=data.SPLITS)
    p.add_argument("commit")
    args=p.parse_args()
    run(args.split,args.commit)
