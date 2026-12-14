"""Test if changing the visual read should also change photo evidence for words."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.conditional_patch_response import study as pilot
from tf_sbir import photo_word_intervention as model
from tf_sbir.local_lexical_agreement import restore_order
from tf_sbir.data import CLIP_MEAN, CLIP_STD, threaded_batches

data = pilot.data
BRANCH = "research/photo-word-intervention"
PLAN = ("Primary change is the photo word read from the withheld query with original keys and values, "
        "keeping the previously frozen combined geometry on both sides. Hold the sketch fixed. "
        "Require a pilot AP gain on each split, fewer total pilot misses, and a larger equal-split "
        "AP gain than the isolated confidence and word-order controls before proceeding. "
        "Location-only and old visual cosine are mechanistic controls.")


def sources():
    return {**pilot.sources(),**pilot.common.sources(Path(__file__),Path(model.__file__))}


def photo_words(split,original):
    rows = data.evaluate.load_split(pilot.reference.CACHE,split)[4]["photo"]
    reader = pilot.common.capture.reader()
    fiber = pilot.cross.Fiber(reader)
    words = data.word_banks()["target"]
    mu = torch.tensor(CLIP_MEAN,device="cuda")[:,None,None]
    sd = torch.tensor(CLIP_STD,device="cuda")[:,None,None]
    out = defaultdict(list)
    err=0.
    for i,b in enumerate(threaded_batches(data.encode.Pixels(pilot.reference.CACHE/"pixels",rows),64,2,True)):
        imgs = b.cuda(non_blocking=True).permute(0,3,1,2).contiguous().float()/255
        states = model.trace(reader,(imgs-mu)/sd)
        for name,(c,m) in zip(("observed","query","locations"),states,strict=True):
            v,error = pilot.routes.candidate(fiber,c,m,"exchange")
            err=max(err,error)
            out[name].append((100*(v @ words.T)).softmax(1))
        if i%96==0:
            print("word evidence",i,err,flush=True)
    z = {k:torch.cat(v) for k,v in out.items()}
    discrepancy=float((z["observed"]-original).abs().max())
    assert discrepancy<2e-4 and err<1e-4
    assert not any(p.requires_grad for p in reader.visual.parameters())
    z["observed"]=original
    z["order"]=restore_order(z["query"],original)
    z["profile"]=restore_order(original,z["query"])
    return z,err,discrepancy


@torch.inference_mode()
def run(split,commit):
    data.setup()
    q,g,cov,ql,gl,ids,src,matrices,_,info = pilot.processed(split)
    y,err,replay=photo_words(split,g["lex"])
    n=len(ql)
    hist,results = defaultdict(list),{}
    arrays = dict(query_index=ids,class_id=ql.numpy(),source_id=src.cpu().numpy())
    for name,p in y.items():
        arrays["photo_"+name] = torch.stack((p.argmax(1).float(),p.amax(1),-torch.special.xlogy(p,p).sum(1),
                                             (p-g["lex"]).abs().sum(1)/2),1).cpu().numpy()
    for i in range(0,n,64):
        sl = slice(i,i+64)
        t,_,_,like=pilot.common.similarities(q,g,cov,sl)
        for visual in ("original","withheld"):
            v = matrices[visual]
            geom = ((t+v[:n][sl] @ v[n:].T)/2)*like
            for name,p in y.items():
                score = (q["lex"][sl] @ p.T)*geom
                ap = data.metric(score,ql[sl],gl,split,canonical=i==0)
                diag=pilot.origin.rows(score,src[sl],ql[sl].cuda(),gl.cuda()).cpu()
                hist[visual+"_"+name].append(torch.cat((ap,diag),1))
        if i%256==0:
            print("scored",i,flush=True)
    for k,vals in hist.items():
        x = arrays[k] = torch.cat(vals).numpy()
        results[k] = dict(ap_p=(100*x[:,:2].mean(0,dtype=float)).tolist(),misses=int((x[:,1]==0).sum()),
                          source=int((x[:,-2]<11).sum()),within=int((x[:,-3]<11).sum()))
        print(k,results[k],flush=True)
    f = data.OUT/f"words-{split}.npz"
    np.savez_compressed(f,**arrays)
    data.encode.write_json(f.with_suffix(".json"),dict(**info,pilot=n,sources=sources(),plan=PLAN,
        photo_columns=("first_word","peak","entropy","total_variation"),columns=("AP","P",*pilot.origin.SINGLES),
        target_error=err,target_replay=replay,results=results,seed=42,branch=BRANCH,commit=commit,
        npz_sha256=data.encode.sha(f)))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("split",choices=data.SPLITS)
    p.add_argument("commit")
    args=p.parse_args()
    run(args.split,args.commit)
