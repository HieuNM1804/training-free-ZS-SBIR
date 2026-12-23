"""Full-gallery evaluation of appearance overlap and the conditional visual residual."""

import argparse
from pathlib import Path
import time

import numpy as np
import torch

from experiments.fixed_photo_reference import bank,breadth,extend,study
from experiments.text_visual_fusion import encode,evaluate
from tf_sbir import reference_prototypes as model
from tf_sbir.fixed_photo_reference import FixedPhotos


NAMES=["native_gauss","patch_gauss","native_angular","patch_angular","visual_vlad_b1","named_residual","prototype_b1"]


def sources():
    return {**study.sources(),**{p.relative_to(bank.ROOT).as_posix():encode.sha(p) for p in
            (Path(__file__),Path(model.__file__),Path(extend.__file__),Path(breadth.__file__))}}


def select(size):
    files=[bank.DEST/f"prototypes-{size}-pilot-{s}.json" for s in bank.SPLITS[:2]]
    records=[evaluate.read(p) for p in files];assert all(r["sources"]==sources() for r in records)
    vals={n:np.mean([r["scores"][n] for r in records],axis=0).tolist() for n in ["previous","public_word_factor",*NAMES]}
    best=lambda pool:max(pool,key=lambda n:tuple(vals[n]))
    candidates=["previous","public_word_factor",best(NAMES[:4]),best(NAMES[4:])]
    encode.write_json(bank.DEST/f"prototypes-{size}-shortlist.json",{"scores":vals,"candidates":candidates,
        "sources":sources(),"inputs":[encode.sha(p) for p in files]})
    print(size,candidates,flush=True)


@torch.inference_mode()
def run(split,size,phase):
    torch.set_num_threads(1);torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    started=time.monotonic();prefix="" if size=="small" else size+"-"
    meta=evaluate.read(bank.DEST/(prefix+"anchors.json"));path=bank.DEST/(prefix+"anchors.pt")
    assert meta["rows_excluded"]==0 and meta["bank_sha256"]==encode.sha(path)
    mem=torch.load(path,mmap=True,weights_only=True);assert len(mem["ids"])==meta["rows"]
    m=model.Prototypes(FixedPhotos(bank.ROOT/"baselines/text601_k8_sum",mem))
    if split=="tuberlin":
        decision=evaluate.read(bank.DEST/"decision.json");assert phase=="full" and decision["prototype_sources"]==sources()
        ns=decision["tu_proto"]
    elif phase=="full":
        lock=evaluate.read(bank.DEST/f"prototypes-{size}-shortlist.json");assert lock["sources"]==sources();ns=lock["candidates"]
    else:ns=None
    q,g,ql,gl,rows,classes,cov=evaluate.load_split(bank.OLD,split)
    idx=study.subset(rows["sketch"]) if phase=="pilot" else np.arange(len(ql))
    q={k:v[idx] for k,v in q.items()};ql=ql[idx]
    qf=study.factors(m,q,"sketch");gf=study.factors(m,g,"photo")
    mk,pk=(200,200) if split=="sketchy_2" else (0,100)
    hist={}
    for i in range(0,len(idx),64):
        sl=slice(i,i+64);scores=model.scores(qf,gf,sl)
        names=list(scores) if ns is None else list(dict.fromkeys(["baseline1","previous","public_word_factor",*ns,
            "public_words","wrong","visual_vlad_only","residual_only","named_no_image",
            *[n+x for n in ns if n in ("native_gauss","patch_gauss") for x in ("_alone","_no_image")]]))
        for n in names:
            x=scores[n].cpu()
            if phase=="full" and (n=="baseline1" or split=="tuberlin" and n==decision["primary"]):
                val=evaluate.evaluate_batch(list(zip(x,ql[sl],strict=True)),gl,mk,pk)
            else:
                val=evaluate.batched_metrics(x,ql[sl],gl,mk,pk)
                if i==0:
                    ref=evaluate.evaluate_batch([(x[0],ql[i])],gl,mk,pk)
                    assert (ref[0]-val[0]).abs().max()<1e-6
            hist.setdefault(n,[]).append(val)
        if i%4096==0:print(size,phase,split,i,flush=True)
    arr={n:torch.cat(v).numpy() for n,v in hist.items()};f=bank.DEST/f"prototypes-{size}-{phase}-{split}.npz"
    np.savez_compressed(f,**arr,class_id=ql.numpy(),query_index=idx)
    scores={n:(v.mean(0,dtype=np.float64)*100).tolist() for n,v in arr.items()}
    encode.write_json(f.with_suffix(".json"),{"sources":sources(),"scores":scores,"phase":phase,"split":split,"size":size,
        "anchors":meta["rows"],"bank":meta["bank_sha256"],"queries":len(idx),"photos":len(gl),"classes":classes,"coverage":cov,
        "npz_sha256":encode.sha(f),"hardware":torch.cuda.get_device_name(),"seconds":time.monotonic()-started})
    print(size,split,sorted([(round(v[0],3),k) for k,v in scores.items()],reverse=True)[:7],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--size",choices=("small","broad"),required=True)
    p.add_argument("--phase",choices=("pilot","full"),default="pilot");p.add_argument("--split",choices=bank.SPLITS)
    p.add_argument("--shortlist",action="store_true");a=p.parse_args()
    if a.shortlist:select(a.size)
    else:run(a.split,a.size,a.phase)
