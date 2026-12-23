"""Replicate the query-only intervention with exactly the same per-query rotation angle."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.conditional_response import study
from experiments.text_visual_fusion import encode,evaluate
from tf_sbir import conditional_response
from tf_sbir.text_visual_fusion import TextQuery


@torch.inference_mode()
def run(k,beta,split):
    torch.manual_seed(42)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    assert split in study.SPLITS[:2]
    meta=evaluate.read(study.REFS/"anchors.json")
    f=study.REFS/"anchors.pt"
    assert meta["rows_excluded"]==0 and meta["rows"]==meta["original"]==4096 and encode.sha(f)==meta["bank_sha256"]
    ref=torch.load(f,mmap=True,weights_only=True)
    m=TextQuery(study.ROOT/"baselines/text601_k8_sum/constants.pt")
    query=study.query()
    u=ref["native"].cuda()
    frame=conditional_response.ResponseFrame(u,ref["patch"].cuda(),query(m,u,k,beta))
    q,g,ql,gl,paths,cats,cov=evaluate.load_split(study.CACHE,split)
    t=query(m,q["native"],k,beta)
    nouns=torch.cat([m.describe(x)[1][:,0].cpu() for x in q["native"].split(128)]).numpy()
    gallery=F.normalize((g["patch"]-frame.mu)@frame.white,dim=1)@frame.frame.T
    class_means=F.normalize(F.one_hot(gl,num_classes=len(cats)).float(),p=1,dim=0).cuda()
    history={}
    by_class={}
    metric_k,p_k=(200,200) if split=="sketchy_2" else (0,100)
    for i in range(0,len(ql),64):
        sl=slice(i,i+64)
        b=t[sl]@g["native"].T
        z=frame.read(q["patch"][sl],t[sl],"sketch")
        scores={"baseline1":b}
        for n in ("raw","perp","null"):
            v=z[n]@gallery.T
            scores[n+"/b1"]=.75*b+.25*v
        for n,x in scores.items():
            by_class.setdefault(n,[]).append((x@class_means).cpu())
            x=x.cpu()
            y=evaluate.batched_metrics(x,ql[sl],gl,metric_k,p_k)
            if i==0:
                official=evaluate.evaluate_batch([(x[0],ql[0])],gl,metric_k,p_k)
                assert (official[0]-y[0]).abs().max()<1e-6
            history.setdefault(n,[]).append(y)
        if i%4096==0:print(k,beta,split,i,flush=True)
    arrays={n:torch.cat(h).numpy() for n,h in history.items()}
    result={n:(v.mean(0,dtype=np.float64)*100).tolist() for n,v in arrays.items()}
    labels=ql.numpy()
    _,classes=np.unique(labels,return_inverse=True)
    count=np.bincount(classes)
    # Class-cluster paired bootstrap, retaining the official query-weighted estimand.
    sums=np.bincount(classes,weights=100*(arrays["perp/b1"][:,0].astype(float)-arrays["null/b1"][:,0]))
    draws=np.random.default_rng(42).integers(len(count),size=(5000,len(count)))
    ci=np.quantile(sums[draws].sum(1)/count[draws].sum(1),[.025,.975]).tolist()
    path=study.OUT/f"matched-r{k}b{beta}-{split}.npz"
    np.savez_compressed(path,**arrays,class_id=labels,query_index=np.arange(len(labels)))
    collision=study.diagnosis(by_class,ql,nouns,t,paths["sketch"])
    record={"split":split,"queries":len(ql),"photos":len(gl),"coverage":cov,"k":k,"beta":beta,"seed":42,
        "sources":{**study.sources(),"experiments/conditional_response/matched_angle.py":encode.sha(Path(__file__))},
        "bank":meta["bank_sha256"],"scores":result,"matched_null_delta_95_class_ci":ci,"collision":collision,
        "npz_sha256":encode.sha(path),"gpu":torch.cuda.get_device_name()}
    encode.write_json(path.with_suffix(".json"),record)
    print(split,result,ci,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--k",type=int,required=True)
    p.add_argument("--beta",type=int,required=True)
    p.add_argument("--split",choices=study.SPLITS[:2],required=True)
    a=p.parse_args()
    run(a.k,a.beta,a.split)
