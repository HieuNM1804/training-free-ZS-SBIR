"""Measure B1 invariance, its visual complement, and matched-angle controls on official galleries."""

import argparse
import ast
from collections import defaultdict
import hashlib
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from experiments.text_visual_fusion import encode,evaluate,protocol
from tf_sbir import text_bottleneck as mechanism
from tf_sbir.text_visual_fusion import TextQuery,check_file


ROOT=Path(__file__).resolve().parents[2]
CACHE=Path("/kaggle/working/text-query-visual-fusion/run")
REF=Path("/kaggle/working/fixed-photo-reference-sbir/results-standard-rows")
OUT=ROOT/"results"
SPLITS=("sketchy_1","sketchy_2","tuberlin")
FAMILIES={"differential":("blind_query/b1","blind_both/b1"),"finite":("fiber_query/b1","fiber_both/b1")}


def sources():
    return {p:encode.sha(ROOT/p) for p in ("experiments/text_bottleneck_fibers/study.py",
        "tf_sbir/text_bottleneck.py","tf_sbir/text_visual_fusion.py","tf_sbir/metrics.py",
        "experiments/text_visual_fusion/evaluate.py","docs/results/beta30-text-baseline-v1/reference_query.py")}


def archive():
    path=ROOT/"docs/results/beta30-text-baseline-v1/reference_query.py"
    check_file(path,protocol.REFERENCE_SHA)
    fn=next(n for n in ast.parse(path.read_bytes()).body if isinstance(n,ast.FunctionDef) and n.name=="query")
    env={"torch":torch,"normalize":F.normalize}
    exec(compile(ast.Module(body=[fn],type_ignores=[]),str(path),"exec"),env)
    return env["query"]


def pilot_indices(paths):
    by=defaultdict(list)
    for i,p in enumerate(paths):by[p.split("/")[2]].append(i)
    return np.sort([i for ids in by.values() for i in sorted(ids,key=lambda j:hashlib.sha256(
        ("latent-42/"+paths[j]).encode()).digest())[:32]])


def prefix(k,beta):
    return f"k{k}-beta{beta}-"


def select(k,beta):
    pr=prefix(k,beta)
    files=[OUT/(pr+"pilot-"+s+".json") for s in SPLITS[:2]]
    records=[evaluate.read(f) for f in files]
    assert all(r["sources"]==sources() for r in records)
    opts=[n for ns in FAMILIES.values() for n in ns]
    vals={n:np.mean([r["scores"][n] for r in records],axis=0).tolist() for n in opts}
    choose={group:max(ns,key=lambda n:tuple(vals[n])) for group,ns in FAMILIES.items()}
    encode.write_json(OUT/(pr+"shortlist.json"),{"k":k,"beta":beta,"sources":sources(),
        "candidates":list(choose.values()),"families":choose,"scores":vals,"inputs":[encode.sha(f) for f in files]})
    print(choose,vals,flush=True)


def read_features(model,data,k,beta,diagnose):
    buf=defaultdict(list)
    for i in range(0,len(data["native"]),96):
        s=slice(i,i+96)
        for n,v in model.read(data["native"][s],data["patch"][s],k,beta,diagnose=diagnose).items():
            buf[n].append(v)
    return {n:torch.cat(v) for n,v in buf.items()}


def bootstrap(left,right,labels):
    classes,inverse=np.unique(labels,return_inverse=True)
    count=np.bincount(inverse)
    sums=np.bincount(inverse,weights=100*(left.astype(float)-right))
    draws=np.random.default_rng(42).integers(len(classes),size=(5000,len(classes)))
    return np.quantile(sums[draws].sum(1)/count[draws].sum(1),[.025,.975]).tolist()


def natural_pairs(text,cls_scores,labels,paths):
    # Labels and other sketches enter only this diagnosis, after every retrieval score is final.
    # Match to the closest text of another class, using each sketch once. Thresholds refer
    # to the actual full B1 query cosine; sharing a single name is insufficient.
    order=sorted(range(len(labels)),key=lambda i:hashlib.sha256(("natural-42/"+paths[i]).encode()).digest())
    norm=text.cpu().numpy()
    used=np.zeros(len(labels),dtype=bool)
    # Retain the nearest opposite-class neighbor for each sketch, then take disjoint edges.
    closest=[]
    for step in range(0,len(order),128):
        ids=np.asarray(order[step:step+128])
        sim=norm[ids]@norm.T
        sim[labels[ids,None]==labels[None,:]]=-np.inf
        jj=sim.argmax(1)
        closest.extend((float(v),int(i),int(j)) for v,i,j in zip(sim[np.arange(len(ids)),jj],ids,jj))
    pairs=[]
    for cos,i,j in sorted(closest,key=lambda x:-x[0]):
        if not used[i] and not used[j]:
            pairs.append((i,j,cos));used[i]=used[j]=True
    arrays={n:torch.cat(v).numpy() for n,v in cls_scores.items()}
    result={}
    for threshold in (0.,.95,.99):
        group=[p for p in pairs if p[2]>=threshold]
        if not group:
            result[str(threshold)]={"pairs":0}
            continue
        i,j,cs=map(np.array,zip(*group))
        a,b=labels[i],labels[j]
        res={"pairs":len(i),"median_text_cosine":float(np.median(cs)),"arms":{}}
        for n,x in arrays.items():
            margin=(x[i,a]-x[i,b])-(x[j,a]-x[j,b])
            res["arms"][n]={"correct":int((margin>0).sum()),"tied":int((margin==0).sum()),
               "accuracy":float(((margin>0)+.5*(margin==0)).mean())}
        result[str(threshold)]=res
    return result


@torch.inference_mode()
def run(k,beta,split,phase):
    start=time.monotonic()
    torch.set_num_threads(1)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    OUT.mkdir(exist_ok=True)
    pr=prefix(k,beta)
    if split=="tuberlin":
        lock=evaluate.read(OUT/"decision.json")
        assert phase=="full" and (lock["k"],lock["beta"])==(k,beta) and lock["sources"]==sources()
        selected=lock["candidates"]
    elif phase=="full":
        lock=evaluate.read(OUT/(pr+"shortlist.json"))
        assert lock["sources"]==sources()
        selected=lock["candidates"]
    else:selected=None
    info=evaluate.read(REF/"anchors.json")
    f=REF/"anchors.pt"
    assert info["rows_excluded"]==0 and info["rows"]==info["original"]==4096 and encode.sha(f)==info["bank_sha256"]
    refs=torch.load(f,weights_only=True,mmap=True)
    assert len(refs["ids"])==4096
    m=TextQuery(ROOT/"baselines/text601_k8_sum/constants.pt")
    method=mechanism.Bottleneck(m,refs["patch"])
    q,g,ql,gl,paths,classes,cov=evaluate.load_split(CACHE,split)
    idx=pilot_indices(paths["sketch"]) if phase=="pilot" else np.arange(len(ql))
    q={n:x[idx] for n,x in q.items()}
    ql=ql[idx]
    qr=read_features(method,q,k,beta,True)
    gr=read_features(method,g,k,beta,False)
    gr["native"]=g["native"]
    old=archive()(m,q["native"],k,beta)
    error=float((qr["text"]-old).abs().max())
    assert error<2e-6
    qr["text"]=old
    mk,pk=(200,200) if split=="sketchy_2" else (0,100)
    class_weights=F.normalize(F.one_hot(gl,num_classes=len(classes)).float(),p=1,dim=0).cuda()
    history=defaultdict(list)
    cls_scores=defaultdict(list)
    for i in range(0,len(idx),64):
        sl=slice(i,i+64)
        s=mechanism.scores({n:x[sl] for n,x in qr.items()},gr)
        controls=["baseline1","white/b1","white/image","blind_query/b1","wrong_query/b1","readable_query/b1",
            "code/b1","fiber_query/b1","fiber_wrong/b1"]
        names=list(s) if selected is None else list(dict.fromkeys([*controls,*selected,
            *[n.replace("/b1","/image") for n in selected]]))
        for n in names:
            mat=s[n].cpu()
            if phase=="full" and (n=="baseline1" or split=="tuberlin" and n==lock["primary"]):
                mvals=evaluate.evaluate_batch(list(zip(mat,ql[sl],strict=True)),gl,mk,pk)
            else:
                mvals=evaluate.batched_metrics(mat,ql[sl],gl,mk,pk)
                if i%2048==0:
                    official=evaluate.evaluate_batch([(mat[0],ql[i])],gl,mk,pk)
                    assert (mvals[0]-official[0]).abs().max()<1e-6
            history[n].append(mvals)
            if n in controls:cls_scores[n].append((s[n]@class_weights).cpu())
        if i%4096==0:print(k,beta,phase,split,i,flush=True)
    arrays={n:torch.cat(v).numpy() for n,v in history.items()}
    diagnostics={n:x.cpu().numpy() for n,x in qr.items() if x.ndim==1}
    matched=natural_pairs(old,cls_scores,ql.numpy(),[paths["sketch"][i] for i in idx])
    file=OUT/(pr+phase+"-"+split+".npz")
    np.savez_compressed(file,**arrays,**diagnostics,query_index=idx,class_id=ql.numpy())
    scores={n:(x.mean(0,dtype=np.float64)*100).tolist() for n,x in arrays.items()}
    approx={n:float(np.median(x)) for n,x in diagnostics.items() if not n.startswith("same_")}
    for degrees in (1,10):
        approx[f"same_support_{degrees}"]=int(diagnostics[f"same_support_{degrees}"].sum())
        approx[f"same_error_{degrees}"]=float(diagnostics[f"same_error_{degrees}"].max())
    ci={n:bootstrap(arrays[a][:,0],arrays[b][:,0],ql.numpy()) for n,a,b in
        [("blind_minus_control","blind_query/b1","wrong_query/b1"),("fiber_minus_control","fiber_query/b1","fiber_wrong/b1")]}
    encode.write_json(file.with_suffix(".json"),{"split":split,"phase":phase,"k":k,"beta":beta,"queries":len(ql),
        "photos":len(gl),"coverage":cov,"classes":classes,"scores":scores,"sources":sources(),"seed":42,
        "hardware":torch.cuda.get_device_name(),"bank":info["bank_sha256"],"anchors":4096,"k_query_replay_error":error,
        "diagnostics":approx,"natural_different_class_pairs":matched,"paired_map_95ci":ci,
        "npz_sha256":encode.sha(file),"seconds":time.monotonic()-start})
    print(phase,split,sorted([(round(v[0],3),n) for n,v in scores.items()],reverse=True)[:8],approx,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--k",type=int,choices=(8,16),default=16)
    p.add_argument("--beta",type=int,choices=(30,),default=30)
    p.add_argument("--split",choices=SPLITS)
    p.add_argument("--phase",choices=("pilot","full"),default="pilot")
    p.add_argument("--shortlist",action="store_true")
    args=p.parse_args()
    if args.shortlist:select(args.k,args.beta)
    else:run(args.k,args.beta,args.split,args.phase)
