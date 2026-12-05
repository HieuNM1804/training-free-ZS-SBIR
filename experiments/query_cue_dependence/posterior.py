"""Tune a single B1 posterior, used for both semantic compatibility and the continuous B1 query."""

import argparse
from collections import defaultdict
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from experiments.query_cue_dependence import study
from experiments.text_visual_fusion import encode,evaluate
from tf_sbir.text_visual_fusion import TextQuery


# The earlier published B1 sweep supplies all support widths and temperatures.
GRID=[(k,b) for k in (4,8,16,32,64,128,601) for b in (10,30,100)]
ARMS=("b1_geometry","equal","word_visual","effective","independent_words")


def sources():
    return {**study.sources(),"experiments/query_cue_dependence/posterior.py":encode.sha(Path(__file__))}


def key(mode,k,b):
    return f"{mode}/k{k}/beta{b}"


def split_key(n):
    mode,ks,bs=n.split("/")
    return mode,int(ks[1:]),int(bs[4:])


def select():
    files=[study.OUT/f"posterior-pilot-{s}.json" for s in study.SPLITS[:2]]
    rs=[evaluate.read(f) for f in files];assert all(r["sources"]==sources() for r in rs)
    vals={key(a,k,b):np.mean([r["scores"][key(a,k,b)] for r in rs],axis=0).tolist() for a in ARMS for k,b in GRID}
    chosen={a:max([key(a,k,b) for k,b in GRID],key=lambda n:tuple(vals[n])) for a in ARMS}
    pairs=sorted({(16,30),(601,10),*(split_key(n)[1:] for n in chosen.values())})
    encode.write_json(study.OUT/"posterior-shortlist.json",{"sources":sources(),"by_arm":chosen,"pairs":pairs,
        "candidates":[key(a,k,b) for k,b in pairs for a in ARMS],"scores":vals,"inputs":[encode.sha(f) for f in files]})
    print(chosen,pairs,flush=True)


@torch.inference_mode()
def run(split,phase):
    start=time.monotonic()
    torch.set_num_threads(1);torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    if split=="tuberlin":
        lock=evaluate.read(study.OUT/"decision.json");assert phase=="full" and lock["posterior_sources"]==sources()
        candidates=lock["posterior_candidates"]
        plan=sorted({split_key(n)[1:] for n in candidates})
    elif phase=="full":
        lock=evaluate.read(study.OUT/"posterior-shortlist.json");assert lock["sources"]==sources()
        plan=list(map(tuple,lock["pairs"]));candidates=lock["candidates"]
    else:plan=GRID;candidates=None
    q,g,ql,gl,paths,classes,cov,idx,meta,err=study.prepare(split,phase,601,10)
    model=TextQuery(study.ROOT/"baselines/text601_k8_sum/constants.pt")
    # Reuse the original geometry. All k/beta pairs operate on identical visual queries.
    u=F.normalize(q["u"].double(),dim=1)
    u=F.normalize(u-(u@model.domain)@model.domain.T,dim=1)
    u=F.normalize(u-(u@model.common)@model.common.T,dim=1)
    logits=F.normalize((u@model.input_basis)*model.input_scale,dim=1)@model.atoms.T
    lengths=model.output_atoms.norm(dim=1)
    hist=defaultdict(list);mk,pk=(200,200) if split=="sketchy_2" else (0,100)
    for i in range(0,len(ql),64):
        sl=slice(i,i+64)
        v=q["v"][sl]@g["v"].T
        gate0=q["p"][sl]@g["p"].T
        known=gate0*(.75*(q["b1_dual"][sl]@g["h"].T)+.25*v)
        def score(n,x,canon=False):
            mat=x.cpu()
            if canon:
                val=evaluate.evaluate_batch(list(zip(mat,ql[sl],strict=True)),gl,mk,pk)
            else:
                val=evaluate.batched_metrics(mat,ql[sl],gl,mk,pk)
                if i==0:
                    ref=evaluate.evaluate_batch([(mat[0],ql[0])],gl,mk,pk)
                    assert (val[0]-ref[0]).abs().max()<1e-6
            hist[n].append(val)
        score("observed",known,phase=="full")
        for k,beta in plan:
            val,ids=logits[sl].topk(k,dim=1)
            p=torch.zeros_like(logits[sl]);p.scatter_(1,ids,(beta*val).softmax(1))
            t=F.normalize(model.to_output(p@model.target),dim=1).float()
            b=t@g["u"].T
            gate=p.float()@g["p"].T
            eff=F.normalize(p*lengths,p=1,dim=1).float()@g["p"].T
            joint=.75*b+.25*v
            scores={"b1_geometry":gate*joint,"equal":gate*(b+v)/2,"word_visual":gate*v,
                "effective":eff*joint,"independent_words":gate0*joint}
            for a,x in scores.items():
                n=key(a,k,beta)
                if candidates is None or n in candidates:score(n,x,split=="tuberlin" and n==lock["primary"])
            if phase=="full":
                for a,x in (("gate_only",gate),("b1_only",b),("white_b1",joint),("gated_b1",gate*b)):
                    score(key(a,k,beta),x)
        if i%1024==0:print(phase,split,i,len(plan),flush=True)
    arrays={n:torch.cat(x).numpy() for n,x in hist.items()}
    f=study.OUT/f"posterior-{phase}-{split}.npz";np.savez_compressed(f,**arrays,class_id=ql.numpy(),query_index=idx)
    vals={n:(v.mean(0,dtype=np.float64)*100).tolist() for n,v in arrays.items()}
    encode.write_json(f.with_suffix(".json"),{"split":split,"phase":phase,"sources":sources(),"scores":vals,
        "queries":len(ql),"photos":len(gl),"coverage":cov,"classes":classes,"pairs":plan,"anchors":4096,
        "bank":meta["bank_sha256"],"npz_sha256":encode.sha(f),"seed":42,"hardware":torch.cuda.get_device_name(),
        "seconds":time.monotonic()-start})
    print(split,sorted([(round(v[0],3),n) for n,v in vals.items()],reverse=True)[:7],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--shortlist",action="store_true")
    p.add_argument("--phase",choices=("pilot","full"),default="pilot");p.add_argument("--split",choices=study.SPLITS)
    a=p.parse_args()
    if a.shortlist:select()
    else:run(a.split,a.phase)
