"""Represent every image by how its 49 patch contributions respond to the same 4,096 seen photos."""

import argparse
import hashlib
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from experiments.fixed_photo_reference import bank,study
from experiments.text_visual_fusion import encode,evaluate
from tf_sbir.fixed_photo_reference import FixedPhotos,correlate


REGIONS=Path("/kaggle/working/latent-evidence-sbir/regions")
REGION_SHA="ecb933d72e8925d14ce6ea89065a2f2acea6f6b0199dfedf5c765e80d7f047fa"
CACHE=bank.ROOT/"local-response-standard"


def sources():
    return {**study.sources(),str(Path(__file__).relative_to(bank.ROOT)):encode.sha(__file__)}


@torch.inference_mode()
def extract(worker):
    torch.set_num_threads(1);torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32=False
    info=evaluate.read(bank.DEST/"anchors.json")
    assert info["rows"]==4096 and info["rows_excluded"]==0 and encode.sha(bank.DEST/"anchors.pt")==info["bank_sha256"]
    anchor=torch.load(bank.DEST/"anchors.pt",mmap=True,weights_only=True)["patch"].cuda().T.contiguous()
    CACHE.mkdir(exist_ok=True);processed=0;check=0.
    for n in range(worker,evaluate.read(bank.OLD/"staged.json")["chunks"],2):
        manifest=evaluate.read(bank.OLD/f"chunk-{n:04}.json")
        sig=(encode.rows_digest(manifest),info["bank_sha256"],REGION_SHA,encode.sha(__file__))
        file=CACHE/f"{n:04}.pt"
        if file.exists():
            assert tuple(torch.load(file,mmap=True,weights_only=True)["signature"])==sig
            continue
        d=torch.load(REGIONS/f"{n:04}.pt",mmap=True,weights_only=True)
        assert d["signature"][0]==sig[0] and d["signature"][2]==REGION_SHA
        out={"soft":[],"max":[]}
        for i in range(0,len(manifest),32):
            x=F.normalize(d["vectors"][i:i+32].cuda().float(),dim=2)
            mass=F.normalize(d["mass"][i:i+32].cuda(),p=1,dim=1)
            sim=(x.half()@anchor.half()).float()
            if i==0 and n%32<2:
                check=max(check,(sim[:1,:,:31]-(x[:1]@anchor[:,:31])).abs().max().item())
                assert check<1e-3
            soft=(torch.logsumexp(30*sim+mass.clamp_min(1e-20).log()[:,:,None],dim=1)/30)
            peak=sim.max(dim=1).values
            assert torch.isfinite(soft).all() and (soft<=peak+2e-6).all()
            out["soft"].append(soft.cpu().half());out["max"].append(peak.cpu().half())
        tmp=file.with_suffix(".partial");torch.save({"signature":sig,**{k:torch.cat(v) for k,v in out.items()}},tmp);tmp.replace(file)
        processed+=len(manifest)
        if n%32<2:print(worker,n,processed,flush=True)
    encode.write_json(CACHE/f"worker-{worker}.json",{"code":encode.sha(__file__),"rows":processed,
          "bank":info["bank_sha256"],"gpu":torch.cuda.get_device_name(),"max_dot_error":check})


def read(rows,split,bank_hash):
    ordered=rows["sketch"]+rows["photo"];pos={p:i for i,p in enumerate(ordered)}
    dest={k:torch.empty((len(ordered),4096),dtype=torch.float16) for k in ("soft","max")};filled=set()
    for n in range(evaluate.read(bank.OLD/split/"ready.json")["through_chunk"]):
        manifest=evaluate.read(bank.OLD/f"chunk-{n:04}.json");ids=[(i,pos[p]) for i,p in enumerate(manifest) if p in pos]
        if not ids:continue
        file=CACHE/f"{n:04}.pt"
        for _ in range(900):
            if file.exists():break
            time.sleep(1)
        d=torch.load(file,mmap=True,weights_only=True)
        assert tuple(d["signature"])==(encode.rows_digest(manifest),bank_hash,REGION_SHA,encode.sha(__file__))
        src,dst=map(list,zip(*ids));assert filled.isdisjoint(dst);filled.update(dst)
        for k in dest:dest[k][dst]=d[k][src]
    assert len(filled)==len(ordered)
    nq=len(rows["sketch"])
    return ({k:v[:nq].cuda().float() for k,v in dest.items()},{k:v[nq:].cuda().float() for k,v in dest.items()})


def rankers(ref,feat,learned,role):
    u,p=feat["native"],feat["patch"]
    q=role=="sketch"
    t=torch.cat([ref.model.describe(x)[0] for x in u.split(128)]) if q else u
    word=(100*(u@(ref.source if q else ref.target).T)).softmax(1)
    av=correlate(p@ref.patch.T);soft=correlate(learned["soft"]);peak=correlate(learned["max"])
    return {"t":t,"p":p,"word":word,"mean":av,"soft":soft,"max":peak,
        "excess":F.normalize(soft-av,dim=1),"text_ref":correlate(t@ref.native.T)}


def scores(x,y,sl):
    dot=lambda k:x[k][sl]@y[k].T
    b=dot("t");v=dot("p");w=dot("word");old=.75*b+.25*v
    s={"baseline1":b,"previous":old,"public_word_factor":w*old,"words_alone":w}
    for k in ("mean","soft","max","excess"):
        visual=dot(k);f=.75*b+.25*visual
        s[k+"/image"]=visual;s[k+"/b1"]=f;s[k+"/words"]=w*f
        s[k+"/no_text"]=w*visual
    s["wrong_anchor"]=.75*b+.25*(x["soft"][sl].roll(971,1)@y["soft"].T)
    return s


def select():
    js=[evaluate.read(bank.DEST/f"local-pilot-{s}.json") for s in bank.SPLITS[:2]]
    assert all(j["sources"]==sources() for j in js)
    ns=["previous","public_word_factor"]+[k+"/"+m for k in ("mean","soft","max","excess") for m in ("b1","words")]
    means={n:np.mean([j["scores"][n] for j in js],axis=0).tolist() for n in ns}
    best=[max((n for n in ns if n.endswith("/"+m)),key=lambda n:tuple(means[n])) for m in ("b1","words")]
    encode.write_json(bank.DEST/"local-shortlist.json",{"sources":sources(),"scores":means,
        "candidates":["previous","public_word_factor",*best]})


@torch.inference_mode()
def run(split,phase):
    torch.set_num_threads(1);torch.manual_seed(42);torch.backends.cuda.matmul.allow_tf32=False
    info=evaluate.read(bank.DEST/"anchors.json")
    assert info["rows"]==4096 and info["rows_excluded"]==0 and info["bank_sha256"]==encode.sha(bank.DEST/"anchors.pt")
    ref=FixedPhotos(bank.ROOT/"baselines/text601_k8_sum",torch.load(bank.DEST/"anchors.pt",weights_only=True,mmap=True))
    if split=="tuberlin":
        d=evaluate.read(bank.DEST/"decision.json");assert d["local_sources"]==sources() and phase=="full";selected=d["tu_local"]
    elif phase=="full":
        d=evaluate.read(bank.DEST/"local-shortlist.json");assert d["sources"]==sources();selected=d["candidates"]
    else:selected=None
    q,g,ql,gl,rows,classes,cov=evaluate.load_split(bank.OLD,split)
    idx=study.subset(rows["sketch"]) if phase=="pilot" else np.arange(len(ql))
    q={k:x[idx] for k,x in q.items()};ql=ql[idx];rows={**rows,"sketch":[rows["sketch"][i] for i in idx]}
    lq,lg=read(rows,split,info["bank_sha256"])
    qr=rankers(ref,q,lq,"sketch");gr=rankers(ref,g,lg,"photo")
    hist={};mk,pk=(200,200) if split=="sketchy_2" else (0,100)
    for i in range(0,len(idx),64):
        sl=slice(i,i+64);batch=scores(qr,gr,sl)
        names=list(batch) if selected is None else list(dict.fromkeys(["baseline1","previous","public_word_factor",*selected,
            "mean/b1","mean/image","wrong_anchor","words_alone"]+[n.split("/")[0]+"/image" for n in selected if "/" in n]))
        for n in names:
            x=batch[n].cpu()
            if phase=="full" and (n=="baseline1" or split=="tuberlin" and n==d["primary"]):
                m=evaluate.evaluate_batch(list(zip(x,ql[sl],strict=True)),gl,mk,pk)
            else:
                m=evaluate.batched_metrics(x,ql[sl],gl,mk,pk)
                if i==0:
                    refm=evaluate.evaluate_batch([(x[0],ql[i])],gl,mk,pk)
                    assert (refm[0]-m[0]).abs().max()<1e-6
            hist.setdefault(n,[]).append(m)
    arr={n:torch.cat(v).numpy() for n,v in hist.items()};file=bank.DEST/f"local-{phase}-{split}.npz"
    np.savez_compressed(file,**arr,class_id=ql.numpy(),query_index=idx)
    m={n:(v.mean(0,dtype=np.float64)*100).tolist() for n,v in arr.items()}
    encode.write_json(file.with_suffix(".json"),{"sources":sources(),"scores":m,"phase":phase,"split":split,"queries":len(idx),
        "photos":len(gl),"classes":classes,"coverage":cov,"anchors":4096,"bank":info["bank_sha256"],
        "npz_sha256":encode.sha(file),"hardware":torch.cuda.get_device_name()})
    print(split,sorted([(round(y[0],3),k) for k,y in m.items()],reverse=True)[:6],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--worker",type=int);p.add_argument("--shortlist",action="store_true")
    p.add_argument("--phase",choices=("pilot","full"),default="pilot");p.add_argument("--split",choices=bank.SPLITS)
    a=p.parse_args()
    if a.worker is not None:extract(a.worker)
    elif a.shortlist:select()
    else:run(a.split,a.phase)
