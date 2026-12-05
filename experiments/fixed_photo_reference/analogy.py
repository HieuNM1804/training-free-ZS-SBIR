"""Test a paired, source-to-target word readout shift from the same unlabeled seen photos."""

import argparse
from pathlib import Path
import time

import numpy as np
import torch

from experiments.fixed_photo_reference import bank,breadth,extend,study
from experiments.text_visual_fusion import encode,evaluate
from tf_sbir import photo_analogy as model
from tf_sbir.fixed_photo_reference import FixedPhotos


GROUPS={"transfer":["native","patch","b1","eight","reverse","half"],
        "visual":["white_b1","white_dual","white_dual_centered"],
        "named_visual":["white_public_words","white_dual_public_words"]}


def sources():
    return {**study.sources(),**{p.relative_to(bank.ROOT).as_posix():encode.sha(p) for p in
            (Path(__file__),Path(model.__file__),Path(extend.__file__),Path(breadth.__file__))}}


def select(size):
    files=[bank.DEST/f"analogy-{size}-pilot-{s}.json" for s in bank.SPLITS[:2]]
    rows=[evaluate.read(f) for f in files];assert all(d["sources"]==sources() for d in rows)
    names=["previous","public_word_factor"]+sum(GROUPS.values(),[])
    means={n:np.mean([d["scores"][n] for d in rows],axis=0).tolist() for n in names}
    best={k:max(ns,key=lambda n:tuple(means[n])) for k,ns in GROUPS.items()}
    encode.write_json(bank.DEST/f"analogy-{size}-shortlist.json",{"sources":sources(),"scores":means,
        "candidates":list(dict.fromkeys(["previous","public_word_factor",*best.values()])),
        "by_group":best,"inputs":[encode.sha(f) for f in files]})
    print(size,best,flush=True)


@torch.inference_mode()
def run(split,size,phase):
    torch.manual_seed(42);torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    start=time.monotonic()
    prefix="" if size=="small" else size+"-"
    meta=evaluate.read(bank.DEST/(prefix+"anchors.json"));path=bank.DEST/(prefix+"anchors.pt")
    assert meta["rows_excluded"]==0 and encode.sha(path)==meta["bank_sha256"]
    memory=torch.load(path,weights_only=True,mmap=True);assert len(memory["ids"])==meta["rows"]
    a=model.Analogy(FixedPhotos(bank.ROOT/"baselines/text601_k8_sum",memory))
    if split=="tuberlin":
        decision=evaluate.read(bank.DEST/"decision.json")
        assert phase=="full" and decision["analogy_sources"]==sources()
        sel=decision["tu_analogy"]
    elif phase=="full":
        choose=evaluate.read(bank.DEST/f"analogy-{size}-shortlist.json");assert choose["sources"]==sources()
        sel=choose["candidates"]
    else:sel=None
    q,g,ql,gl,rows,classes,cov=evaluate.load_split(bank.OLD,split)
    idx=study.subset(rows["sketch"]) if phase=="pilot" else np.arange(len(ql))
    q={k:v[idx] for k,v in q.items()};ql=ql[idx]
    qf=study.factors(a,q,"sketch");gf=study.factors(a,g,"photo")
    mk,pk=(200,200) if split=="sketchy_2" else (0,100)
    hist={}
    for i in range(0,len(ql),64):
        sl=slice(i,i+64);scores=model.scores(qf,gf,sl)
        selected=list(scores) if sel is None else list(dict.fromkeys(["baseline1","previous","public_word_factor",*sel,
                 "words","wrong","global_b1","global_patch","white_image",
                 *[n+x for n in sel if n in ("native","patch","b1") for x in ("_alone","_no_image")]]))
        for n in selected:
            sims=scores[n].cpu()
            if phase=="full" and (n=="baseline1" or split=="tuberlin" and n==decision["primary"]):
                vals=evaluate.evaluate_batch(list(zip(sims,ql[sl],strict=True)),gl,mk,pk)
            else:
                vals=evaluate.batched_metrics(sims,ql[sl],gl,mk,pk)
                if i==0:
                    ref=evaluate.evaluate_batch([(sims[0],ql[i])],gl,mk,pk)
                    assert (vals[0]-ref[0]).abs().max()<1e-6
            hist.setdefault(n,[]).append(vals)
        if i%4096==0:print(size,phase,split,i,flush=True)
    arr={n:torch.cat(v).numpy() for n,v in hist.items()}
    f=bank.DEST/f"analogy-{size}-{phase}-{split}.npz"
    np.savez_compressed(f,**arr,query_index=idx,class_id=ql.numpy())
    scores={n:(v.mean(0,dtype=np.float64)*100).tolist() for n,v in arr.items()}
    encode.write_json(f.with_suffix(".json"),{"sources":sources(),"scores":scores,"phase":phase,"split":split,
       "size":size,"anchors":meta["rows"],"bank":meta["bank_sha256"],"queries":len(ql),"photos":len(gl),
       "classes":classes,"coverage":cov,"seconds":time.monotonic()-start,"hardware":torch.cuda.get_device_name(),
       "npz_sha256":encode.sha(f)})
    print(size,split,sorted([(round(v[0],3),n) for n,v in scores.items()],reverse=True)[:7],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--size",choices=("small","larger","broad"),required=True)
    p.add_argument("--phase",choices=("pilot","full"),default="pilot");p.add_argument("--split",choices=bank.SPLITS)
    p.add_argument("--shortlist",action="store_true");a=p.parse_args()
    if a.shortlist:select(a.size)
    else:run(a.split,a.size,a.phase)
