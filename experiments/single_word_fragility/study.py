"""Inspect every one of the 601 hypothetical lexical deletions with the fixed geometry."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from experiments.patch_relation_geometry import cross
from tf_sbir import lexical_deletion_diagnostic as model

data=cross.data
BRANCH="research/single-word-fragility"
NAMES=("query","first_wrong","boundary_wrong","best_correct","overall_winner")


def sources():
    return {**cross.sources(),**cross.common.sources(Path(__file__),Path(model.__file__))}


@torch.inference_mode()
def run(split,commit):
    data.setup()
    q,g,cov,src,ql,gl,paths,classes,coverage,idx,meta,err,replay=cross.inputs(split)
    k=200 if split=="sketchy_2" else 100
    words=data.word_banks()
    qa=(100*(q["u"]@words["source"].T)).softmax(1)
    ga=(100*(g["u"]@words["target"].T)).softmax(1)
    labels,gallery=ql.cuda(),gl.cuda()
    arrays=dict(class_id=ql.numpy(),source_id=src.cpu().numpy(),query_index=idx)
    results={}
    for name,a,b in (("plain",qa,ga),("local",q["lex"],g["lex"])):
        hist=defaultdict(list)
        count=0
        for i in range(0,len(ql),128):
            sl=slice(i,i+128)
            if name=="plain":
                geom=q["text"][sl]@g["u"].T
            else:
                t,v,_,like=cross.common.similarities(q,g,cov,sl)
                geom=((t+v)/2)*like
            correct=labels[sl,None]==gallery[None]
            m,w,e,p,h,hit,n=model.all_words(a[sl],b,geom,correct,k,chunk=32)
            count+=n
            for col,x in (("counts",m.int()),("word",w.short()),("effect",e.int()),("mass",p.float()),("weighted",h)):
                hist[col].append(x.cpu().numpy())
            hist["bits"].append(np.packbits(hit.cpu().numpy(),axis=1))
            if i%2048==0:
                print(name,i,count,flush=True)
        z={t:np.concatenate(r) for t,r in hist.items()}
        arrays.update({name+"_"+t:x for t,x in z.items()})
        pre=z["counts"][:,0]>=k
        some=z["counts"][:,1]<k
        all_fail=z["counts"][:,2]>=k
        h=z["effect"]<k
        results[name]=dict(misses=int(pre.sum()),rescuable=int((pre&some).sum()),
            vulnerable=int((~pre&all_fail).sum()),recovered=h[pre].sum(0).tolist(),broken=(~h[~pre]).sum(0).tolist(),
            expected_rescues=float(z["weighted"][pre].sum()),expected_losses=float((1-z["weighted"][~pre]).sum()),repair=count)
        print(name,results[name],flush=True)
    out=data.OUT/f"deletions-{split}.npz"
    np.savez_compressed(out,**arrays)
    data.encode.write_json(out.with_suffix(".json"),dict(split=split,classes=classes,coverage=coverage,k=k,
        queries=len(ql),photos=len(gl),seed=42,device=torch.cuda.get_device_name(),branch=BRANCH,commit=commit,
        columns=("initial","minimum","maximum","argmin","argmax","successful_deletions"),cases=NAMES,
        label_diagnostic=True,words=601,bank=meta["bank_sha256"],b1_error=err,replay=replay,sources=sources(),
        results=results,npz_sha256=data.encode.sha(out)))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("split",choices=data.SPLITS)
    p.add_argument("commit")
    args=p.parse_args()
    run(args.split,args.commit)
