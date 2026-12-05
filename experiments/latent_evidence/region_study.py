"""Cosines of joint visual and noun representations; no gallery-wide adaptation."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from experiments.latent_evidence import local_features, regions, study
from experiments.text_visual_fusion import evaluate, encode
from tf_sbir.latent_evidence import Dictionaries, fixed_query, VISUAL_WEIGHT


OUT=study.ROOT/"results"
POOLS=("b1","raw","region")
FIELDS=("local_fusion","word","word_text","shared_global","joint","b1_joint","word_and_local")


def signature():
    return {**study.signature(),**{str(Path(m.__file__).relative_to(study.ROOT)):encode.sha(m.__file__)
            for m in (local_features,regions)},str(Path(__file__).relative_to(study.ROOT)):encode.sha(__file__)}


def load_local(rows, split, pools):
    ordered=rows["sketch"]+rows["photo"]
    pos={n:i for i,n in enumerate(ordered)}
    keys=["balanced"]+[p+"_"+suffix for p in pools for suffix in ("v","id","w")]
    target={}
    done=set()
    total=evaluate.read(study.CACHE/split/"ready.json")["through_chunk"]
    raw_code=encode.sha(local_features.__file__)+encode.sha(regions.__file__)+encode.sha(study.mechanism.__file__)
    for n in range(total):
        names=evaluate.read(study.CACHE/f"chunk-{n:04}.json")
        pairs=[(i,pos[name]) for i,name in enumerate(names) if name in pos]
        if not pairs:
            continue
        path=local_features.ARCHIVE/f"{n:04}.pt"
        for _ in range(600):
            if path.exists():
                break
            time.sleep(1)
        data=torch.load(path,mmap=True,weights_only=True)
        assert tuple(data["signature"])==(encode.rows_digest(names),raw_code)
        src,dst=map(list,zip(*pairs))
        assert done.isdisjoint(dst)
        done.update(dst)
        for key in keys:
            val=data["features"][key]
            if key not in target:
                target[key]=torch.empty((len(pos),*val.shape[1:]),dtype=val.dtype)
            target[key][dst]=val[src]
    assert len(done)==len(pos)
    nq=len(rows["sketch"])
    q={k:v[:nq].cuda() for k,v in target.items()}
    g={k:v[nq:].cuda() for k,v in target.items()}
    return q,g


def factors(data,pool,gram):
    z=F.normalize(data[pool+"_v"].float(),dim=2)
    w=data[pool+"_w"].sqrt()
    ids=data[pool+"_id"].long()
    e=gram[ids[:,:,None],ids[:,None,:]]
    selfword=w[:,:,None]*w[:,None,:]*e
    nword=selfword.sum((1,2)).clamp_min(1e-12)
    nvis=(selfword*(z@z.transpose(1,2))).sum((1,2)).clamp_min(1e-12)
    average=F.normalize((w.square()[:,:,None]*z).sum(1),dim=1)
    return z,w,ids,nword,nvis,average


def pair_blocks(qf,gf,gram,sl,gs,b,v):
    qz,qw,qi,nq,vq,qa=qf
    gz,gw,gi,ng,vg,ga=gf
    qn,gn=qi[sl],gi[gs]
    shape=(len(qn),8,len(gn),8)
    cross=qz[sl].flatten(0,1)@gz[gs].flatten(0,1).T
    coupling=(gram[qn.flatten()[:,None],gn.flatten()[None,:]].reshape(shape)
              *qw[sl,:,None,None]*gw[gs].T[None,None,:,:].transpose(2,3))
    common=coupling.sum((1,3))
    image=(coupling*cross.reshape(shape)).sum((1,3))
    word=common/(nq[sl,None]*ng[None,gs]).sqrt()
    local=image/(vq[sl,None]*vg[None,gs]).sqrt()
    w=VISUAL_WEIGHT
    nqj=(1-w)*nq[sl]+w*vq[sl]
    ngj=(1-w)*ng[gs]+w*vg[gs]
    joint=((1-w)*b*common+w*image)/(nqj[:,None]*ngj[None,:]).sqrt()
    return {"local_fusion":(1-w)*b+w*(qa[sl]@ga[gs].T),"word":word,
            "word_text":word*b,"shared_global":word*((1-w)*b+w*v),
            "joint":joint,"b1_joint":(1-w)*b+w*local,
            "word_and_local":(1-w)*b*word+w*local,
            "word_and_patch":(1-w)*b*word+w*v}


def all_names():
    return (["baseline1","previous","balanced","b1_balanced"]
            +[f"{p}/{k}/{mode}" for p in POOLS for k in ("exact","semantic")
              for mode in (*FIELDS,"word_and_patch") if k=="exact" or mode!="local_fusion"])


def mechanisms():
    # Each model always retains both the B1 query and a direct visual comparison.
    return (["previous","b1_balanced"]+[f"{p}/{k}/{mode}" for p in POOLS
            for k in ("exact","semantic") for mode in ("joint","b1_joint","word_and_patch","word_and_local")])


def pilot_lock():
    pilots=[evaluate.read(OUT/f"regions-pilot-{s}.json") for s in study.SPLITS[:2]]
    assert all(r["sources"]==signature() for r in pilots)
    scores={n:np.mean([r["scores"][n] for r in pilots],axis=0).tolist() for n in mechanisms()}
    top=max(scores,key=lambda n:tuple(scores[n]))
    by_source={p:max((n for n in scores if n.startswith(p+"/")),key=lambda n:tuple(scores[n])) for p in POOLS}
    candidates=list(dict.fromkeys(["previous","b1_balanced",*by_source.values(),top]))
    result={"candidates":candidates,"pilot_best":top,"by_source":by_source,"measured":scores,
            "sources":signature(),"input_hashes":[encode.sha(OUT/f"regions-pilot-{s}.json") for s in study.SPLITS[:2]]}
    encode.write_json(OUT/"regions-shortlist.json",result)
    print(top,scores[top],candidates,flush=True)


def comparison_names(selected):
    controls=["baseline1","previous","balanced","b1_balanced"]
    for n in selected:
        if "/" in n:
            p,k,_=n.split("/")
            controls.extend(f"{p}/{k}/{m}" for m in ("word","word_text","shared_global","word_and_patch"))
    return list(dict.fromkeys([*controls,*selected]))


@torch.inference_mode()
def run(split,phase):
    torch.set_num_threads(1)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    start=time.monotonic()
    if phase=="pilot":
        assert split!="tuberlin"
        names=all_names()
    elif split=="tuberlin":
        lock=evaluate.read(OUT/"decision.json")
        assert lock["regional_sources"]==signature()
        names=comparison_names([n for n in lock["tu_regional"]])
    else:
        selection=evaluate.read(OUT/"regions-shortlist.json")
        assert selection["sources"]==signature()
        names=comparison_names(selection["candidates"])
    q,g,ql,gl,rows,categories,coverage=evaluate.load_split(study.CACHE,split)
    idx=study.select_queries(rows["sketch"]) if phase=="pilot" and split!="seen" else np.arange(len(ql))
    q={k:v[idx] for k,v in q.items()}
    ql=ql[idx]
    rows={**rows,"sketch":[rows["sketch"][i] for i in idx]}
    wanted=sorted({n.split("/")[0] for n in names if "/" in n})
    lq,lg=load_local(rows,split,wanted)
    ck=next(Path("/kaggle/input").glob("*/*/clipvit32/ViT-B-32.pt"))
    bank=Dictionaries(study.ROOT/"baselines/text601_k8_sum",ck)
    text,_=fixed_query(bank.text,q["native"])
    atomic=F.normalize(bank.text.output_atoms.float(),dim=1)
    gram={"exact":torch.eye(len(atomic),device="cuda"),"semantic":atomic@atomic.T}
    tables={}
    def measure(name,sims,labels):
        exact=phase=="full" and (name=="baseline1" or split=="tuberlin" and name==lock["primary"])
        m=study.metrics(sims,labels,gl,split,exact)
        if name not in tables:
            tables[name]=[]
            ref=study.metrics(sims[:1],labels[:1],gl,split,True)
            assert (m[0]-ref[0]).abs().max()<1e-6
        tables[name].append(m)
    for p,k in [(None,None)]+[(p,k) for p in wanted for k in gram if any(n.startswith(p+"/"+k+"/") for n in names)]:
        group=[n for n in names if "/" not in n] if p is None else [n for n in names if n.startswith(p+"/"+k+"/")]
        if p is not None:
            qf,gf=factors(lq,p,gram[k]),factors(lg,p,gram[k])
        for begin in range(0,len(idx),48):
            sl=slice(begin,begin+48)
            b=text[sl]@g["native"].T
            v=q["patch"][sl]@g["patch"].T
            if p is None:
                balanced=lq["balanced"][sl]@lg["balanced"].T
                scored={"baseline1":b,"previous":.75*b+.25*v,"balanced":balanced,"b1_balanced":.75*b+.25*balanced}
            else:
                scored={n:torch.empty_like(b) for n in group}
                for lo in range(0,len(gl),768):
                    gs=slice(lo,lo+768)
                    batch=pair_blocks(qf,gf,gram[k],sl,gs,b[:,gs],v[:,gs])
                    for n in group: scored[n][:,gs]=batch[n.split("/")[-1]]
            for n in group:
                measure(n,scored[n].cpu(),ql[sl])
        print(split,p,k,{n:round(torch.cat(tables[n])[:,0].mean().item()*100,3) for n in group},flush=True)
    arr={n:torch.cat(v).numpy() for n,v in tables.items()}
    npz=OUT/f"regions-{phase}-{split}.npz"
    np.savez_compressed(npz,**arr,query_index=idx,class_id=ql.numpy())
    encode.write_json(npz.with_suffix(".json"),{"split":split,"phase":phase,"sources":signature(),
        "queries":len(idx),"photos":len(gl),"coverage":coverage,"classes":categories,"npz_sha256":encode.sha(npz),
        "scores":{n:(x.mean(axis=0,dtype=np.float64)*100).tolist() for n,x in arr.items()},
        "seconds":time.monotonic()-start,"hardware":torch.cuda.get_device_name(),"seed":42})


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--split",choices=("seen",)+study.SPLITS)
    p.add_argument("--phase",choices=("pilot","full"),default="pilot")
    p.add_argument("--shortlist",action="store_true")
    a=p.parse_args()
    if a.shortlist: pilot_lock()
    else: run(a.split,a.phase)
