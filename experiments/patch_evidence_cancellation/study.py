"""Compare global and spatially marginalized evidence with the exact same unperturbed CLIP logit."""

import argparse
from collections import defaultdict
import hashlib
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from experiments.patch_evidence_cancellation import capture
from experiments.text_visual_fusion import encode,evaluate
from tf_sbir.text_visual_fusion import TextQuery,check_file


ROOT=capture.ROOT
OUT=ROOT/"results"
SPLITS=("sketchy_1","sketchy_2","tuberlin")
FAMILIES={"local_words":["exact_mix/q","exact_marginal/q","exact_mix/g","exact_marginal/g","exact_mix/both","exact_marginal/both"],
    "local_b1":["local16/b1","local16/posterior","local601/b1","local601/posterior"]}


def sources():
    return {p:encode.sha(ROOT/p) for p in ("experiments/patch_evidence_cancellation/study.py",
        "experiments/patch_evidence_cancellation/capture.py","tf_sbir/patch_logit_evidence.py",
        "tf_sbir/text_visual_fusion.py","experiments/text_visual_fusion/evaluate.py","tf_sbir/metrics.py")}


def metric(x):
    x=x.double().cpu();mu=x.mean(0);c=x-mu
    e,u=torch.linalg.eigh(c.T@c/len(c));s=(e.clamp_min(0)+e.mean()).sqrt()
    return mu.float().cuda(),((u/s)@u.T).float().cuda(),((u*s)@u.T).float().cuda()


class Nouns:
    def __init__(self):
        self.m=TextQuery(ROOT/"baselines/text601_k8_sum/constants.pt")
        d=self.m.domain;eye=torch.eye(512,dtype=torch.float64,device=d.device)
        self.L=((eye-d@d.T)@(eye-self.m.common@self.m.common.T)@(self.m.input_basis*self.m.input_scale)).float()
        self.a=self.m.atoms.float()

    def logits(self,u):
        return F.normalize(u@self.L,dim=-1)@self.a.T

    def posterior(self,x,k,beta):
        if k==x.shape[-1]:return (beta*x).softmax(-1)
        v,i=x.topk(k,dim=-1)
        return torch.zeros_like(x).scatter_(-1,i,(beta*v).softmax(-1))

    def read(self,p):
        return F.normalize((p.double()@self.m.output_atoms).float(),dim=1)


def retrieve(paths,through,role,noun):
    positions=defaultdict(list)
    for i,p in enumerate(paths):positions[p].append(i)
    fields={};filled=set()
    for n in range(through):
        rows=evaluate.read(capture.CACHE/f"chunk-{n:04}.json")
        pairs=[(i,j) for i,p in enumerate(rows) for j in positions.get(p,())]
        if not pairs:continue
        file=capture.DEST/f"{n:04}.pt"
        until=time.monotonic()+1800
        while not file.exists() and time.monotonic()<until:time.sleep(2)
        raw=torch.load(file,mmap=True,weights_only=True)
        assert tuple(raw["signature"])==(encode.rows_digest(rows),capture.signature())
        raw=raw["fields"]
        src,dst=map(list,zip(*pairs))
        assert filled.isdisjoint(dst);filled.update(dst)
        for j in range(0,len(src),48):
            si,di=src[j:j+48],dst[j:j+48]
            x={k:raw[k][si].cuda() for k in raw if k!="directions" and k!="mass" and k!="null"}
            if role=="sketch":
                z=raw["directions"][si].cuda().float()
                mass=raw["mass"][si].cuda()
                local=raw["null"][si].cuda()[:,None,:]+x["variation"][:,None,None]*z
                logits=noun.logits(local)
                for k,b in ((16,30),(601,10)):
                    p=(mass[:,:,None]*noun.posterior(logits,k,b)).sum(1)
                    x["local"+str(k)+"_p"]=p;x["local"+str(k)+"_t"]=noun.read(p)
            for k,v in x.items():
                if k not in fields:fields[k]=torch.empty((len(paths),*v.shape[1:]),dtype=v.dtype)
                fields[k][di]=v.cpu()
    assert len(filled)==len(paths)
    return {k:v.cuda() for k,v in fields.items()}


def entropy_matched(logits,posterior):
    # Diagnostic: preserve all native word ranks and match only the entropy
    # of the spatial posterior by solving a scalar monotone equation.
    target=-(posterior*posterior.clamp_min(1e-30).log()).sum(1,keepdim=True)
    lo=torch.zeros_like(target);hi=torch.full_like(target,4096)
    for _ in range(24):
        t=(lo+hi)/2;lp=(t*logits).log_softmax(1);h=-(lp.exp()*lp).sum(1,keepdim=True)
        lo=torch.where(h>target,t,lo);hi=torch.where(h>target,hi,t)
    return (((lo+hi)/2)*logits).softmax(1)


def scores(q,g,sl):
    b=q["t"][sl]@g["native"].T
    v=q["white"][sl]@g["white"].T
    f=.75*(q["dt"][sl]@g["du"].T)+.25*v
    w=q["p"][sl]@g["p"].T
    out={"baseline1":b,"white_b1":.75*b+.25*v,"native":w*f,"words_only":w,"geometry":f}
    for k in ("exact_mix","exact_marginal","coordinate_control_mix","coordinate_control_marginal",
              "value_control_mix","value_control_marginal","entropy_mix","entropy_marginal"):
        sq=q[k][sl]@g["p"].T
        sg=q["p"][sl]@g[k].T
        both=q[k][sl]@g[k].T
        out[k+"/q"]=sq*f
        out[k+"/g"]=sg*f
        out[k+"/both"]=both*f
        out[k+"/lexical_q"]=sq
    for k in ("local16","local601"):
        pp=q[k+"_p"][sl]@g["p"].T
        tt=q[k+"_t"][sl]@g["native"].T
        out[k+"/b1"]=.75*tt+.25*v
        out[k+"/posterior"]=pp*(.75*tt+.25*v)
        out[k+"/text"]=tt;out[k+"/gate"]=pp
    return out


def select():
    files=[OUT/f"pilot-{s}.json" for s in SPLITS[:2]]
    rs=[evaluate.read(f) for f in files];assert all(r["sources"]==sources() for r in rs)
    vals={n:np.mean([r["scores"][n] for r in rs],0).tolist() for ns in FAMILIES.values() for n in ns}
    best={k:max(ns,key=lambda n:tuple(vals[n])) for k,ns in FAMILIES.items()}
    encode.write_json(OUT/"shortlist.json",{"sources":sources(),"scores":vals,"candidates":list(best.values()),
        "by_family":best,"inputs":[encode.sha(f) for f in files]})
    print(best,flush=True)


@torch.inference_mode()
def run(split,phase):
    start=time.monotonic();torch.manual_seed(42);torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    if split=="tuberlin":
        lock=evaluate.read(OUT/"decision.json");assert phase=="full" and lock["sources"]==sources();ns=lock["candidates"]
    elif phase=="full":
        lock=evaluate.read(OUT/"shortlist.json");assert lock["sources"]==sources();ns=lock["candidates"]
    else:ns=None
    meta=evaluate.read(capture.REF/"anchors.json");bankfile=capture.REF/"anchors.pt"
    assert meta["rows"]==meta["original"]==4096 and meta["rows_excluded"]==0 and encode.sha(bankfile)==meta["bank_sha256"]
    anchors=torch.load(bankfile,mmap=True,weights_only=True);assert len(anchors["ids"])==4096
    pmu,pw,_=metric(anchors["patch"]);_,iw,dual=metric(anchors["native"])
    noun=Nouns()
    file=ROOT/"baselines/text601_k8_sum/raw-text-bank.pt"
    check_file(file,"c7ef4b484b47cac539b3127a4f19c7eda3ea48efd7892f4e7e761d43950a0b1e")
    bank=torch.load(file,map_location="cuda",weights_only=True)
    q,g,ql,gl,paths,classes,cov=evaluate.load_split(capture.CACHE,split)
    by=defaultdict(list)
    for i,p in enumerate(paths["sketch"]):by[p.split("/")[2]].append(i)
    idx=np.sort([i for ids in by.values() for i in sorted(ids,key=lambda j:hashlib.sha256(
       ("latent-42/"+paths["sketch"][j]).encode()).digest())[:32]]) if phase=="pilot" else np.arange(len(ql))
    q={n:v[idx] for n,v in q.items()};ql=ql[idx]
    through=evaluate.read(capture.CACHE/split/"ready.json")["through_chunk"]
    q.update(retrieve([paths["sketch"][i] for i in idx],through,"sketch",noun))
    g.update(retrieve(paths["photo"],through,"photo",noun))
    for key,d in (("source",q),("target",g)):
        logits=d["native"]@F.normalize(bank[key].float(),dim=1).T
        d["p"]=(100*logits).softmax(1)
        d["entropy_mix"]=entropy_matched(logits,d["exact_mix"])
        d["entropy_marginal"]=entropy_matched(logits,d["exact_marginal"])
        d["white"]=F.normalize((d["patch"]-pmu)@pw,dim=1)
    from experiments.text_visual_fusion import protocol
    import ast
    ref=ROOT/"docs/results/beta30-text-baseline-v1/reference_query.py";check_file(ref,protocol.REFERENCE_SHA)
    defn=next(n for n in ast.parse(ref.read_bytes()).body if isinstance(n,ast.FunctionDef) and n.name=="query")
    env={"torch":torch,"normalize":F.normalize};exec(compile(ast.Module(body=[defn],type_ignores=[]),str(ref),"exec"),env)
    q["t"]=env["query"](noun.m,q["native"],601,10)
    q["dt"]=F.normalize(q["t"]@dual,dim=1);g["du"]=F.normalize(g["native"]@iw,dim=1)
    hist=defaultdict(list);mk,pk=(200,200) if split=="sketchy_2" else (0,100)
    for i in range(0,len(ql),64):
        sl=slice(i,i+64);mats=scores(q,g,sl)
        if ns is None:names=list(mats)
        else:
            spatial=next(n for n in ns if n.startswith("exact_"));typ,side=spatial.split("/")
            names=list(dict.fromkeys(["baseline1","white_b1","native","words_only","geometry","exact_mix/q","exact_mix/lexical_q",
                *ns,*[typ.replace("exact",mode)+"/"+side for mode in ("coordinate_control","value_control","entropy")],
                *[n.split("/")[0]+"/text" for n in ns if n.startswith("local")]]))
        for n in names:
            x=mats[n].cpu()
            if phase=="full" and (n=="native" or split=="tuberlin" and n==lock["primary"]):
                m=evaluate.evaluate_batch(list(zip(x,ql[sl],strict=True)),gl,mk,pk)
            else:
                m=evaluate.batched_metrics(x,ql[sl],gl,mk,pk)
                if i%2048==0:
                    chk=evaluate.evaluate_batch([(x[0],ql[i])],gl,mk,pk);assert (chk[0]-m[0]).abs().max()<1e-6
            hist[n].append(m)
        if i%4096==0:print(phase,split,i,flush=True)
    a={n:torch.cat(v).numpy() for n,v in hist.items()}
    file=OUT/f"{phase}-{split}.npz";np.savez_compressed(file,**a,class_id=ql.numpy(),query_index=idx,
        sketch_variation=q["variation"].cpu().numpy(),sketch_net_fraction=q["net_fraction"].cpu().numpy())
    vals={n:(v.mean(0,dtype=np.float64)*100).tolist() for n,v in a.items()}
    agg={r:{n:float(d[n].median()) for n in ("variation","net_fraction")} for r,d in (("sketch",q),("photo",g))}
    encode.write_json(file.with_suffix(".json"),{"sources":sources(),"phase":phase,"split":split,"scores":vals,
        "queries":len(ql),"photos":len(gl),"coverage":cov,"classes":classes,"bank":meta["bank_sha256"],"anchors":4096,
        "npz_sha256":encode.sha(file),"seed":42,"median_variation":agg,"hardware":torch.cuda.get_device_name(),
        "seconds":time.monotonic()-start})
    print(split,sorted([(round(v[0],3),n) for n,v in vals.items()],reverse=True)[:8],agg,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--shortlist",action="store_true");p.add_argument("--split",choices=SPLITS)
    p.add_argument("--phase",choices=("pilot","full"),default="pilot");a=p.parse_args()
    if a.shortlist:select()
    else:run(a.split,a.phase)
