"""Ablate within-head spatial selection and cross-head mixing with B1 held fixed."""

import argparse
import hashlib
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from experiments.attention_contrast import heads
from experiments.text_visual_fusion import evaluate,encode
from tf_sbir.text_visual_fusion import TextQuery,CHECKPOINT_SHA


OUT=heads.ROOT/"results"
SPLITS=("sketchy_1","sketchy_2","tuberlin")
CANDIDATES=["previous"]+[f"{mode}_{space}/b1" for mode in ("selected","contrast")
             for space in ("sum","diagonal","unit_heads") if not (mode=="selected" and space=="sum")]


def sources():
    return {p.relative_to(heads.ROOT).as_posix():encode.sha(p) for p in (Path(__file__),Path(heads.__file__),
            Path(evaluate.__file__),heads.ROOT/"tf_sbir/text_visual_fusion.py",heads.ROOT/"tf_sbir/metrics.py")}


def load(rows,split):
    names=rows["sketch"]+rows["photo"]
    pos={p:i for i,p in enumerate(names)}
    a=torch.empty((len(names),12,64)); b=torch.empty_like(a)
    filled=set()
    count=evaluate.read(heads.CACHE/split/"ready.json")["through_chunk"]
    for n in range(count):
        manifest=evaluate.read(heads.CACHE/f"chunk-{n:04}.json")
        pairs=[(i,pos[name]) for i,name in enumerate(manifest) if name in pos]
        if not pairs: continue
        path=heads.DEST/f"{n:04}.pt"
        for _ in range(600):
            if path.exists(): break
            time.sleep(1)
        pack=torch.load(path,mmap=True,weights_only=True)
        assert tuple(pack["signature"])==(encode.sha(heads.__file__),CHECKPOINT_SHA,encode.rows_digest(manifest))
        src,dst=map(list,zip(*pairs));assert filled.isdisjoint(dst);filled.update(dst)
        a[dst]=pack["chosen"][src]; b[dst]=pack["uniform"][src]
    assert len(filled)==len(names)
    return a.cuda(),b.cuda()


def feature(a,b,linear,name):
    mode,space=name.split("_",1)
    x={"contrast":a-b,"uniform":b,"selected":a}[mode]
    proj=torch.einsum("bhd,hdf->bhf",x,linear)
    if space=="sum": v=proj.sum(1)
    elif space=="diagonal": v=proj.flatten(1)
    elif space=="unit_heads": v=F.normalize(proj,dim=2).flatten(1)
    else: raise KeyError(space)
    return F.normalize(v,dim=1)


def shortlist():
    partial=[evaluate.read(OUT/f"pilot-{s}.json") for s in SPLITS[:2]]
    assert all(x["sources"]==sources() for x in partial)
    scores={n:np.mean([x["scores"][n] for x in partial],0).tolist() for n in CANDIDATES}
    best=max(CANDIDATES,key=lambda n:tuple(scores[n]))
    winners=[max([n for n in CANDIDATES if n.startswith(x) or n=="previous"],key=lambda n:tuple(scores[n])) for x in ("selected","contrast")]
    result={"best":best,"full_candidates":list(dict.fromkeys(["previous",*winners,best])),
            "scores":scores,"sources":sources(),"inputs":[encode.sha(OUT/f"pilot-{s}.json") for s in SPLITS[:2]]}
    encode.write_json(OUT/"shortlist.json",result)
    print(best,scores[best],flush=True)


@torch.inference_mode()
def run(split,phase):
    torch.set_num_threads(1);torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    start=time.monotonic()
    q,g,ql,gl,rows,classes,coverage=evaluate.load_split(heads.CACHE,split)
    idx=np.arange(len(ql))
    if phase=="pilot" and split!="seen":
        assert split!="tuberlin"
        groups={}
        for i,n in enumerate(rows["sketch"]): groups.setdefault(n.split("/")[2],[]).append(i)
        idx=np.sort([i for ids in groups.values() for i in sorted(ids,key=lambda j:hashlib.sha256(
                    ("latent-42/"+rows["sketch"][j]).encode()).digest())[:32]])
    q={k:v[idx] for k,v in q.items()};ql=ql[idx]
    rows={**rows,"sketch":[rows["sketch"][i] for i in idx]}
    a,b=load(rows,split); nq=len(ql)
    while not (heads.DEST/"projection.pt").exists(): time.sleep(1)
    mat=torch.load(heads.DEST/"projection.pt",weights_only=True).cuda()
    model=TextQuery(evaluate.ATOM_BANK)
    t=torch.cat([model.describe(v)[0] for v in q["native"].split(128)])
    readouts=[f"{m}_{s}" for m in ("selected","contrast","uniform") for s in ("sum","diagonal","unit_heads")]
    if phase=="full":
        selected=evaluate.read(OUT/"shortlist.json")
        assert selected["sources"]==sources()
        readouts=list(dict.fromkeys(["selected_sum","uniform_sum","contrast_sum"]+
                      [n.split("/")[0] for n in selected["full_candidates"] if n!="previous"]))
        if split=="tuberlin":
            decision=evaluate.read(OUT/"decision.json")
            assert decision["head_sources"]==sources()
    m_k,p_k=(200,200) if split=="sketchy_2" else (0,100)
    arrays={}
    for readout in readouts:
        vec=feature(a,b,mat,readout)
        names=[readout+"/image", "previous" if readout=="selected_sum" else readout+"/b1"]
        if readout=="selected_sum": names+=["baseline1"]
        cache={n:[] for n in names}
        for i in range(0,nq,64):
            j=min(i+64,nq)
            v=vec[i:j]@vec[nq:].T;bb=t[i:j]@g["native"].T
            scores=[v,.75*bb+.25*v,bb]
            for n,x in zip(names,scores):
                sims=x.cpu()
                vals=evaluate.batched_metrics(sims,ql[i:j],gl,m_k,p_k)
                if i==0:
                    ref=evaluate.evaluate_batch([(sims[0],ql[i])],gl,m_k,p_k)
                    assert (ref[0]-vals[0]).abs().max()<1e-6
                cache[n].append(vals)
        arrays.update({n:torch.cat(parts).numpy() for n,parts in cache.items()})
        print(split,readout,{n:round(arrays[n][:,0].mean()*100,3) for n in names},flush=True)
    file=OUT/f"{phase}-{split}.npz"
    np.savez_compressed(file,**arrays,query_index=idx,class_id=ql.numpy())
    encode.write_json(file.with_suffix(".json"),{"split":split,"phase":phase,"sources":sources(),
        "scores":{n:(v.mean(0,dtype=np.float64)*100).tolist() for n,v in arrays.items()},
        "queries":len(idx),"photos":len(gl),"classes":classes,"coverage":coverage,"npz_sha256":encode.sha(file),
        "seconds":time.monotonic()-start,"hardware":torch.cuda.get_device_name()})


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--split",choices=("seen",)+SPLITS)
    p.add_argument("--phase",choices=("pilot","full"),default="pilot")
    p.add_argument("--shortlist",action="store_true")
    args=p.parse_args()
    if args.shortlist:shortlist()
    else:run(args.split,args.phase)
