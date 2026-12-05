"""Test source patch-set coordinates, controlling for source photo grouping and B1 tuning."""

import argparse
import ast
from collections import defaultdict
import hashlib
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from experiments.direct_patch_correspondence import part_anchors as parts,study
from experiments.text_visual_fusion import encode,evaluate,protocol
from tf_sbir.text_visual_fusion import TextQuery,check_file


def sources():
    return {**study.sources(),**{p.relative_to(study.ROOT).as_posix():encode.sha(p) for p in
        (Path(__file__),Path(parts.__file__),study.ROOT/"docs/results/beta30-text-baseline-v1/reference_query.py")}}


def chosen():
    f=parts.REFS/"b1sweep-shortlist.json"
    raw=evaluate.read(f)["pilot_winner_by_family"]["white"]
    _,k,b=raw.split("/")
    return int(k[1:]),int(b[4:]),encode.sha(f)


def attributes(paths,through,signature,geo):
    places=defaultdict(list)
    for i,p in enumerate(paths):places[p].append(i)
    data={n:torch.empty((len(paths),4096),dtype=torch.float16) for n in geo}
    filled=set()
    for n in range(through):
        listed=evaluate.read(study.CACHE/f"chunk-{n:04}.json")
        pairs=[(i,j) for i,p in enumerate(listed) for j in places.get(p,())]
        if not pairs:continue
        f=parts.DEST/f"{n:04}.pt"
        limit=time.monotonic()+1800
        while not f.exists() and time.monotonic()<limit:time.sleep(2)
        pack=torch.load(f,mmap=True,weights_only=True)
        assert tuple(pack["signature"])==(encode.rows_digest(listed),signature)
        src,dst=map(list,zip(*pairs))
        assert filled.isdisjoint(dst)
        filled.update(dst)
        for key in data:data[key][dst]=pack["values"][key][src]
    assert len(filled)==len(paths)
    out={}
    for key,x in data.items():
        s=geo[key]
        mean=s["mean"].cuda()
        centered=x.cuda().float()-mean
        centered-=centered.mean(1,keepdim=True)
        proj=centered@s["basis"].cuda()
        denom=s["eig"].cuda()+s["ridge"]
        for mode,vector in (("raw",centered),("nystrom",proj/denom.sqrt()),("white",proj/denom)):
            out[key+"/"+mode]=F.normalize(vector,dim=1)
    return out


def select():
    files=[study.OUT/f"parts-pilot-{s}.json" for s in study.SPLITS[:2]]
    rs=[evaluate.read(f) for f in files]
    assert all(r["sources"]==sources() for r in rs)
    opts=["original/"+m+"/b1" for m in ("nystrom","white")]
    vals={n:np.mean([r["scores"][n] for r in rs],axis=0).tolist() for n in opts}
    n=max(opts,key=lambda x:tuple(vals[x]))
    encode.write_json(study.OUT/"parts-shortlist.json",{"sources":sources(),"candidates":["white_b1",n],
        "scores":vals,"inputs":[encode.sha(f) for f in files]})
    print(n,vals,flush=True)


@torch.inference_mode()
def run(split,phase):
    started=time.monotonic()
    torch.set_num_threads(1)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    k,beta,param_hash=chosen()
    if split=="tuberlin":
        lock=evaluate.read(study.OUT/"decision.json")
        assert phase=="full" and lock["parts_sources"]==sources() and lock["k"]==k and lock["beta"]==beta
        selected=lock["tu_parts"]
    elif phase=="full":
        lock=evaluate.read(study.OUT/"parts-shortlist.json")
        assert lock["sources"]==sources()
        selected=lock["candidates"]
    else:selected=None
    meta=evaluate.read(parts.REFS/"anchors.json")
    assert meta["rows_excluded"]==0 and meta["rows"]==meta["original"]==4096
    ref_file=parts.REFS/"anchors.pt"
    assert encode.sha(ref_file)==meta["bank_sha256"]
    ref=torch.load(ref_file,mmap=True,weights_only=True)["patch"].double()
    mu=ref.mean(0)
    centered=ref-mu
    e,u=torch.linalg.eigh(centered.T@centered/len(ref))
    white=((u*(e.clamp_min(0)+e.mean()).rsqrt())@u.T).cuda().float()
    mu=mu.cuda().float()
    f=parts.DEST/"geometry.pt"
    until=time.monotonic()+1800
    while not f.exists() and time.monotonic()<until:time.sleep(2)
    geo=torch.load(f,mmap=True,weights_only=True)
    sig=encode.sha(parts.__file__)+study.REGION_SHA+meta["bank_sha256"]
    assert geo["signature"]==sig
    q,g,ql,gl,paths,classes,cov=evaluate.load_split(study.CACHE,split)
    groups=defaultdict(list)
    for i,p in enumerate(paths["sketch"]):groups[p.split("/")[2]].append(i)
    if phase=="pilot":
        idx=np.sort([i for ids in groups.values() for i in sorted(ids,key=lambda j:hashlib.sha256(
            ("latent-42/"+paths["sketch"][j]).encode()).digest())[:32]])
    else:idx=np.arange(len(ql))
    q={n:v[idx] for n,v in q.items()}
    ql=ql[idx]
    through=evaluate.read(study.CACHE/split/"ready.json")["through_chunk"]
    qr=attributes([paths["sketch"][i] for i in idx],through,sig,geo["stats"])
    gr=attributes(paths["photo"],through,sig,geo["stats"])
    f=study.ROOT/"docs/results/beta30-text-baseline-v1/reference_query.py"
    check_file(f,protocol.REFERENCE_SHA)
    node=next(n for n in ast.parse(f.read_bytes()).body if isinstance(n,ast.FunctionDef) and n.name=="query")
    env={"torch":torch,"normalize":F.normalize}
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(f),"exec"),env)
    model=TextQuery(study.ROOT/"baselines/text601_k8_sum/constants.pt")
    text=env["query"](model,q["native"],k,beta)
    qw=F.normalize((q["patch"]-mu)@white,dim=1)
    gw=F.normalize((g["patch"]-mu)@white,dim=1)
    hist=defaultdict(list)
    mk,pk=(200,200) if split=="sketchy_2" else (0,100)
    for i in range(0,len(ql),64):
        sl=slice(i,i+64)
        b=text[sl]@g["native"].T
        v=qw[sl]@gw.T
        scores={"baseline1":b,"white_b1":.75*b+.25*v,"white_only":v}
        for h,x in qr.items():
            mat=x[sl]@gr[h].T
            scores[h+"/image"]=mat
            scores[h+"/b1"]=.75*b+.25*mat
        if selected is None:names=list(scores)
        else:
            primary=next(n for n in selected if n.startswith("original/"))
            mode=primary.split("/")[1]
            names=["baseline1","white_b1","white_only","original/raw/b1","scrambled/raw/b1",
                *[f"{key}/{mode}/{m}" for key in ("original","scrambled") for m in ("b1","image")]]
        for n in names:
            x=scores[n].cpu()
            if phase=="full" and (n=="baseline1" or split=="tuberlin" and n==lock["primary"]):
                val=evaluate.evaluate_batch(list(zip(x,ql[sl],strict=True)),gl,mk,pk)
            else:
                val=evaluate.batched_metrics(x,ql[sl],gl,mk,pk)
                if i==0:
                    refm=evaluate.evaluate_batch([(x[0],ql[0])],gl,mk,pk)
                    assert (refm[0]-val[0]).abs().max()<1e-6
            hist[n].append(val)
        if i%4096==0:print(phase,split,i,flush=True)
    a={n:torch.cat(v).numpy() for n,v in hist.items()}
    file=study.OUT/f"parts-{phase}-{split}.npz"
    np.savez_compressed(file,**a,query_index=idx,class_id=ql.numpy())
    vals={n:(v.mean(0,dtype=np.float64)*100).tolist() for n,v in a.items()}
    encode.write_json(file.with_suffix(".json"),{"sources":sources(),"phase":phase,"split":split,"queries":len(ql),
        "photos":len(gl),"coverage":cov,"classes":classes,"scores":vals,"seed":42,"k":k,"beta":beta,
        "tuning_lock":param_hash,"bank":meta["bank_sha256"],"anchors":4096,"npz_sha256":encode.sha(file),
        "seconds":time.monotonic()-started,"hardware":torch.cuda.get_device_name()})
    print(split,sorted([(round(v[0],3),n) for n,v in vals.items()],reverse=True)[:7],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--shortlist",action="store_true")
    p.add_argument("--phase",choices=("pilot","full"),default="pilot")
    p.add_argument("--split",choices=study.SPLITS)
    args=p.parse_args()
    if args.shortlist:select()
    else:run(args.split,args.phase)
