"""Test visual innovations against B1, with angle-matched and text-collision controls."""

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
from tf_sbir import conditional_response as mechanism
from tf_sbir.text_visual_fusion import TextQuery,check_file


ROOT=Path(__file__).resolve().parents[2]
CACHE=Path("/kaggle/working/text-query-visual-fusion/run")
REFS=Path("/kaggle/working/fixed-photo-reference-sbir/results-standard-rows")
OUT=ROOT/"results"
SPLITS=("sketchy_1","sketchy_2","tuberlin")
PRIMARY_ARMS=("perp/b1","energy/b1","query/b1","gallery/b1")


def sources():
    return {p:encode.sha(ROOT/p) for p in ("experiments/conditional_response/study.py",
        "tf_sbir/conditional_response.py","tf_sbir/text_visual_fusion.py","tf_sbir/metrics.py",
        "experiments/text_visual_fusion/evaluate.py","docs/results/beta30-text-baseline-v1/reference_query.py")}


def query():
    path=ROOT/"docs/results/beta30-text-baseline-v1/reference_query.py"
    check_file(path,protocol.REFERENCE_SHA)
    node=next(n for n in ast.parse(path.read_bytes()).body if isinstance(n,ast.FunctionDef) and n.name=="query")
    env={"torch":torch,"normalize":F.normalize}
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),"exec"),env)
    return env["query"]


def diagnosis(per_class, labels, words, text, paths):
    # Only this post-scoring diagnosis sees labels. Pair disjoint sketches by a
    # text-only rule, and average all the original photos for each evaluated class.
    order=sorted(range(len(labels)),key=lambda i:hashlib.sha256(("collision-42/"+paths[i]).encode()).digest())
    used=np.zeros(len(labels),dtype=bool)
    coll=[]
    t=text.cpu().numpy()
    labels=labels.numpy()
    for i in order:
        if used[i]:
            continue
        pool=np.flatnonzero((words==words[i]) & (labels!=labels[i]) & ~used)
        if not len(pool):
            continue
        sims=t[pool]@t[i]
        j=int(pool[sims.argmax()])
        coll.append((i,j,float(sims.max())))
        used[i]=used[j]=True
    if not coll:
        return {"pairs":0}
    i,j,cos=map(np.array,zip(*coll))
    a,b=labels[i],labels[j]
    out={}
    for name,chunks in per_class.items():
        x=torch.cat(chunks).numpy()
        margin=(x[i,a]-x[i,b])-(x[j,a]-x[j,b])
        out[name]={"positive":int((margin>0).sum()),"ties":int((margin==0).sum()),
            "accuracy_50_on_ties":float(((margin>0)+.5*(margin==0)).mean()),"mean_margin":float(margin.mean())}
    return {"pairs":len(i),"median_text_cosine":float(np.median(cos)),"same_top1_noun":True,
        "pairs_with_distinct_target_classes":len(i),"arms":out}


def select(k,beta):
    prefix=f"r{k}b{beta}-"
    files=[OUT/f"{prefix}pilot-{s}.json" for s in SPLITS[:2]]
    rec=[evaluate.read(f) for f in files]
    assert all(r["sources"]==sources() for r in rec)
    values={n:np.mean([r["scores"][n] for r in rec],axis=0).tolist() for n in PRIMARY_ARMS}
    best=max(PRIMARY_ARMS,key=lambda n:tuple(values[n]))
    encode.write_json(OUT/(prefix+"shortlist.json"),{"sources":sources(),"candidates":["unchanged",best],
        "scores":values,"inputs":[encode.sha(f) for f in files]})
    print(k,beta,best,values[best],flush=True)


@torch.inference_mode()
def run(k,beta,split,phase):
    start=time.monotonic()
    torch.set_num_threads(1)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    pref=f"r{k}b{beta}-"
    if split=="tuberlin":
        lock=evaluate.read(OUT/"decision.json")
        assert phase=="full" and lock["sources"]==sources() and lock["k"]==k and lock["beta"]==beta
        selected=lock["candidates"]
    elif phase=="full":
        lock=evaluate.read(OUT/(pref+"shortlist.json"))
        assert lock["sources"]==sources()
        selected=lock["candidates"]
    else:
        selected=None
    info=evaluate.read(REFS/"anchors.json")
    bank=REFS/"anchors.pt"
    assert info["rows_excluded"]==0 and info["original"]==info["rows"]==4096 and encode.sha(bank)==info["bank_sha256"]
    ref=torch.load(bank,mmap=True,weights_only=True)
    assert len(ref["ids"])==4096
    model=TextQuery(ROOT/"baselines/text601_k8_sum/constants.pt")
    describe=query()
    un=ref["native"].cuda()
    base_text=describe(model,un,k,beta)
    frame=mechanism.ResponseFrame(un,ref["patch"].cuda(),base_text)
    q,g,ql,gl,paths,classes,cov=evaluate.load_split(CACHE,split)
    groups=defaultdict(list)
    for i,p in enumerate(paths["sketch"]):
        groups[p.split("/")[2]].append(i)
    if phase=="pilot":
        idx=np.sort([i for ids in groups.values() for i in sorted(ids,key=lambda j:hashlib.sha256(
            ("latent-42/"+paths["sketch"][j]).encode()).digest())[:32]])
    else:
        idx=np.arange(len(ql))
    q={n:v[idx] for n,v in q.items()}
    ql=ql[idx]
    t=describe(model,q["native"],k,beta)
    nouns=torch.cat([model.describe(x)[1][:,0].cpu() for x in q["native"].split(128)]).numpy()
    gf=defaultdict(list)
    for i in range(0,len(gl),256):
        for n,v in frame.read(g["patch"][i:i+256],g["native"][i:i+256],"photo").items():
            gf[n].append(v)
    gf={n:torch.cat(v) for n,v in gf.items()}
    weights=F.normalize(F.one_hot(gl,num_classes=len(classes)).float(),p=1,dim=0).cuda()
    stats=defaultdict(list)
    perclass=defaultdict(list)
    hist=defaultdict(list)
    mk,pk=(200,200) if split=="sketchy_2" else (0,100)
    for i in range(0,len(ql),64):
        sl=slice(i,i+64)
        qf=frame.read(q["patch"][sl],t[sl],"sketch")
        sums=mechanism.scores(qf,gf,t[sl],g["native"])
        ns=list(sums) if selected is None else list(dict.fromkeys(["baseline1","unchanged","no_projection","white_only",
            "null/b1","null/image","perp/b1","perp/image",*selected,*[n.replace("/b1","/image") for n in selected if "/" in n]]))
        for n in ns:
            x=sums[n].cpu()
            if phase=="full" and (n=="baseline1" or split=="tuberlin" and n==lock["primary"]):
                val=evaluate.evaluate_batch(list(zip(x,ql[sl],strict=True)),gl,mk,pk)
            else:
                val=evaluate.batched_metrics(x,ql[sl],gl,mk,pk)
                if i==0:
                    check=evaluate.evaluate_batch([(x[0],ql[0])],gl,mk,pk)
                    assert (check[0]-val[0]).abs().max()<1e-6
            hist[n].append(val)
            perclass[n].append((sums[n]@weights).cpu())
        for n in ("rho","fraction"):
            stats[n].append(qf[n].cpu())
        if i%4096==0:print(k,beta,phase,split,i,flush=True)
    arr={n:torch.cat(v).numpy() for n,v in hist.items()}
    collision=diagnosis(perclass,ql,nouns,t,[paths["sketch"][i] for i in idx])
    f=OUT/f"{pref}{phase}-{split}.npz"
    np.savez_compressed(f,**arr,query_index=idx,class_id=ql.numpy(),**{n:torch.cat(v).numpy() for n,v in stats.items()})
    vals={n:(v.mean(0,dtype=np.float64)*100).tolist() for n,v in arr.items()}
    encode.write_json(f.with_suffix(".json"),{"sources":sources(),"k":k,"beta":beta,"phase":phase,"split":split,
        "queries":len(ql),"photos":len(gl),"coverage":cov,"classes":classes,"scores":vals,"seed":42,
        "bank":info["bank_sha256"],"anchors":4096,"isometry_error":frame.isometry_error,"collision":collision,
        "median_visual_fraction_after_projection":float(torch.cat(stats["fraction"]).median()),
        "npz_sha256":encode.sha(f),"hardware":torch.cuda.get_device_name(),"seconds":time.monotonic()-start})
    print(split,sorted([(round(v[0],3),n) for n,v in vals.items()],reverse=True)[:6],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--k",type=int,default=8)
    p.add_argument("--beta",type=int,default=30)
    p.add_argument("--split",choices=SPLITS)
    p.add_argument("--phase",choices=("pilot","full"),default="pilot")
    p.add_argument("--shortlist",action="store_true")
    a=p.parse_args()
    if a.shortlist:select(a.k,a.beta)
    else:run(a.k,a.beta,a.split,a.phase)
