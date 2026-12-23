"""Test the final CLIP transfer function at the same fixed visual context, with matched ablations."""

import argparse
from collections import Counter,defaultdict
import hashlib
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from experiments.patch_context_transport import capture
from experiments.text_visual_fusion import encode,evaluate,protocol
from tf_sbir import patch_context as mechanism
from tf_sbir.text_visual_fusion import TextQuery,VisualReadouts,check_file


ROOT=capture.ROOT
OUT=ROOT/"results"
SPLITS=("sketchy_1","sketchy_2","tuberlin")
FAMILIES={
    "image":["common_raw/b1","common_white/b1","common_sketch/b1","common_photo/b1"],
    "text":["strip_b1/white","swap_b1/white","fixed_b1/white"],
    "posterior":["swap_photo/joint","swap_both/joint","strip_both/joint","fixed_both/joint"],
}


def sources():
    return {p:encode.sha(ROOT/p) for p in ("experiments/patch_context_transport/capture.py",
        "experiments/patch_context_transport/study.py","tf_sbir/patch_context.py","tf_sbir/text_visual_fusion.py",
        "experiments/text_visual_fusion/evaluate.py","tf_sbir/metrics.py")}


def collect(paths,through):
    positions=defaultdict(list)
    for i,p in enumerate(paths):positions[p].append(i)
    out={k:torch.empty((len(paths),768)) for k in ("carrier","message")}
    filled=set()
    for n in range(through):
        rows=evaluate.read(capture.CACHE/f"chunk-{n:04}.json")
        ids=[(i,j) for i,p in enumerate(rows) for j in positions.get(p,())]
        if not ids:continue
        f=capture.DEST/f"{n:04}.pt"
        wait=time.monotonic()+1800
        while not f.is_file() and time.monotonic()<wait:time.sleep(2)
        packed=torch.load(f,mmap=True,weights_only=True)
        assert tuple(packed["signature"])==(encode.rows_digest(rows),capture.signature())
        src,dst=map(list,zip(*ids))
        assert filled.isdisjoint(dst);filled.update(dst)
        for k in out:out[k][dst]=packed[k][src]
    assert len(filled)==len(paths)
    return out["carrier"].cuda(),out["message"].cuda()


def text_prior(m,u):
    q=F.normalize(u.double(),dim=1)
    q=F.normalize(q-(q@m.domain)@m.domain.T,dim=1)
    q=F.normalize(q-(q@m.common)@m.common.T,dim=1)
    return F.normalize((q@m.input_basis)*m.input_scale,dim=1)@m.atoms.T


def describe(m,logit,k=16,beta=30):
    val,ids=logit.topk(k,dim=1)
    return F.normalize(m.to_output(((beta*val).softmax(1)[:,:,None]*m.target[ids]).sum(1)),dim=1).float()


def whitening(z):
    x=z.double().cpu()
    mu=x.mean(0)
    c=x-mu
    ev,U=torch.linalg.eigh(c.T@c/len(c))
    w=(U*(ev.clamp_min(0)+ev.mean()).rsqrt())@U.T
    return mu.to(z),w.to(z)


def transfer(reader,c,m,common,medoid):
    visual=reader.visual
    base=mechanism.image_readouts(reader,c,m,common)
    choices={"own_raw":base["own/full"],"common_raw":base["common/full"],"fixed_feature":base["common/feature"],
        "own_unit":base["own/unit_difference"],"own_ln":base["own/ln"],"common_ln":base["common/ln"],
        "own_mlp":base["own/mlp"],"common_mlp":base["common/mlp"],"linear":base["linear"],
        "norm_matched":base["norm_matched/full"],"shuffled":base["shuffled/full"],
        "medoid":mechanism.response(reader,medoid.expand_as(c),m)["full"]}
    mlp=reader.blocks[-1]
    null=F.normalize(visual.ln_post(c+mlp.mlp(mlp.ln_2(c)))@visual.proj,dim=1)
    return choices,null


class CommonContext:
    def __init__(self,reader,model,mem):
        self.reader=reader;self.model=model
        names=[p for p in evaluate.read(capture.CACHE/"seen/rows.json") if p.split("/")[1]=="photo"]
        counts=Counter()
        ids=[]
        for p in names:
            ids.append(hashlib.sha256((p+"\0"+str(counts[p])).encode()).hexdigest());counts[p]+=1
        assert len(names)==4096 and ids==mem["ids"]
        c,m=collect(names,evaluate.read(capture.CACHE/"seen/ready.json")["through_chunk"])
        self.common=c.double().mean(0,keepdim=True).float()
        self.medoid=c[((c-self.common).square().sum(1)).argmin()].unsqueeze(0)
        b=reader.blocks[-1]
        self.null=F.normalize(reader.visual.ln_post(self.common+b.mlp(b.ln_2(self.common)))@reader.visual.proj,dim=1)
        self.null_prior=text_prior(model,self.null)
        ref=defaultdict(list)
        for i in range(0,len(c),128):
            data,_=transfer(reader,c[i:i+128],m[i:i+128],self.common,self.medoid)
            for key in ("own_raw","common_raw"):ref[key].append(data[key])
        self.whiten={k:whitening(torch.cat(v)) for k,v in ref.items()}
        self.whiten["patch"]=whitening(mem["patch"].cuda())
        path=ROOT/"baselines/text601_k8_sum/raw-text-bank.pt"
        check_file(path,"c7ef4b484b47cac539b3127a4f19c7eda3ea48efd7892f4e7e761d43950a0b1e")
        words=torch.load(path,weights_only=True,map_location="cuda")
        self.words={k:F.normalize(words[k].float(),dim=1) for k in ("source","target")}

    def read(self,c,m,native,patch,role):
        out=defaultdict(list)
        sk=role=="sketch"
        words=self.words["source" if sk else "target"]
        for i in range(0,len(c),128):
            sl=slice(i,i+128)
            ds,null=transfer(self.reader,c[sl],m[sl],self.common,self.medoid)
            u=native[sl]
            ds["native"]=u;ds["patch"]=patch[sl];ds["null"]=null
            for key,new in (("patch","white"),("common_raw","common_white"),("own_raw","own_white")):
                mu,W=self.whiten[key]
                ds[new]=F.normalize((ds[key]-mu)@W,dim=1)
            ds["p"]=(100*(u@words.T)).softmax(1)
            ds["swap"]=(100*((u-null+self.null)@words.T)).softmax(1)
            ds["strip"]=(100*((u-null)@words.T)).softmax(1)
            ds["fixed"]=(100*(ds["fixed_feature"]@words.T)).softmax(1)
            if sk:
                prior=text_prior(self.model,u)
                removed=text_prior(self.model,null)
                ds["t"]=describe(self.model,prior)
                ds["strip_b1"]=describe(self.model,prior-removed)
                ds["swap_b1"]=describe(self.model,prior-removed+self.null_prior)
                ds["fixed_b1"]=describe(self.model,text_prior(self.model,ds["fixed_feature"]))
            for name,x in ds.items():out[name].append(x)
        return {n:torch.cat(v) for n,v in out.items()}


def scores(x,y,sl):
    dot=lambda a,b:x[a][sl]@y[b].T
    b=dot("t","native");p=dot("patch","patch");white=dot("white","white")
    joint=(b+p)/2
    out={"baseline1":b,"patch/b1":.75*b+.25*p,"white/b1":.75*b+.25*white,"patch/image":p,
        "word_base/joint":dot("p","p")*joint,"word_base/alone":dot("p","p")}
    for key in ("own_raw","common_raw","own_white","common_white","linear","norm_matched","medoid",
                "own_ln","common_ln","own_mlp","common_mlp","shuffled","own_unit","native","null","fixed_feature"):
        v=dot(key,key)
        out[key+"/image"]=v
        out[key+"/b1"]=.75*b+.25*v
    for key,left,right in (("common_sketch","common_raw","own_raw"),("common_photo","own_raw","common_raw")):
        v=dot(left,right);out[key+"/image"]=v;out[key+"/b1"]=.75*b+.25*v
    for key in ("strip_b1","swap_b1","fixed_b1"):
        t=dot(key,"native");out[key+"/text"]=t;out[key+"/white"]=.75*t+.25*white
    for label,left,right in (("swap_photo","p","swap"),("swap_both","swap","swap"),
                             ("strip_both","strip","strip"),("fixed_both","fixed","fixed")):
        d=dot(left,right);out[label+"/alone"]=d;out[label+"/joint"]=d*joint
    return out


def select():
    files=[OUT/f"pilot-{s}.json" for s in SPLITS[:2]]
    rs=[evaluate.read(p) for p in files]
    assert all(r["sources"]==sources() for r in rs)
    values={n:np.mean([r["scores"][n] for r in rs],axis=0).tolist() for ns in FAMILIES.values() for n in ns}
    best={k:max(ns,key=lambda n:tuple(values[n])) for k,ns in FAMILIES.items()}
    encode.write_json(OUT/"shortlist.json",{"sources":sources(),"families":best,"candidates":list(best.values()),
        "scores":values,"inputs":[encode.sha(f) for f in files]})
    print(best,flush=True)


@torch.inference_mode()
def run(split,phase):
    start=time.monotonic()
    torch.set_num_threads(1)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    OUT.mkdir(exist_ok=True)
    if split=="tuberlin":
        lock=evaluate.read(OUT/"decision.json");assert phase=="full" and lock["sources"]==sources()
        selected=lock["candidates"]
    elif phase=="full":
        lock=evaluate.read(OUT/"shortlist.json");assert lock["sources"]==sources()
        selected=lock["candidates"]
    else:selected=None
    meta=evaluate.read(capture.REF/"anchors.json")
    f=capture.REF/"anchors.pt"
    assert meta["rows"]==meta["original"]==4096 and meta["rows_excluded"]==0 and encode.sha(f)==meta["bank_sha256"]
    ck=capture.CK if capture.CK.is_file() else next(capture.CK.parent.rglob("ViT-B-32.pt"))
    reader=VisualReadouts(ck)
    model=TextQuery(ROOT/"baselines/text601_k8_sum/constants.pt")
    method=CommonContext(reader,model,torch.load(f,mmap=True,weights_only=True))
    q,g,ql,gl,paths,classes,cov=evaluate.load_split(capture.CACHE,split)
    groups=defaultdict(list)
    for i,p in enumerate(paths["sketch"]):groups[p.split("/")[2]].append(i)
    idx=np.sort([i for ids in groups.values() for i in sorted(ids,key=lambda j:hashlib.sha256(
         ("latent-42/"+paths["sketch"][j]).encode()).digest())[:32]]) if phase=="pilot" else np.arange(len(ql))
    q={n:v[idx] for n,v in q.items()};ql=ql[idx]
    through=evaluate.read(capture.CACHE/split/"ready.json")["through_chunk"]
    cq,mq=collect([paths["sketch"][i] for i in idx],through)
    cg,mg=collect(paths["photo"],through)
    qr=method.read(cq,mq,q["native"],q["patch"],"sketch")
    gr=method.read(cg,mg,g["native"],g["patch"],"photo")
    # Compare to the archived B1 function with its exact k and beta, not merely to stored averages.
    import ast
    source=ROOT/"docs/results/beta30-text-baseline-v1/reference_query.py"
    check_file(source,protocol.REFERENCE_SHA)
    node=next(n for n in ast.parse(source.read_bytes()).body if isinstance(n,ast.FunctionDef) and n.name=="query")
    env={"normalize":F.normalize,"torch":torch};exec(compile(ast.Module(body=[node],type_ignores=[]),str(source),"exec"),env)
    official=env["query"](model,q["native"],16,30)
    err=float((official-qr["t"]).abs().max());assert err<2e-6;qr["t"]=official
    hist=defaultdict(list);top=defaultdict(list)
    mk,pk=(200,200) if split=="sketchy_2" else (0,100)
    control=["baseline1","white/b1","patch/b1","word_base/joint","own_raw/b1","own_white/b1",
       "common_raw/b1","common_white/b1","common_ln/b1","own_ln/b1","common_mlp/b1","own_mlp/b1",
       "shuffled/b1","medoid/b1","native/image","null/image","patch/image","common_raw/image"]
    for i in range(0,len(idx),64):
        sl=slice(i,i+64);data=scores(qr,gr,sl)
        names=list(data) if selected is None else list(dict.fromkeys([*control,*selected,
            *[n.split("/")[0]+("/image" if n.endswith("/b1") else "/text" if n.endswith("/white") else "/alone") for n in selected]]))
        for n in names:
            x=data[n].cpu()
            if phase=="full" and (n=="baseline1" or split=="tuberlin" and n==lock["primary"]):
                val=evaluate.evaluate_batch(list(zip(x,ql[sl],strict=True)),gl,mk,pk)
            else:
                val=evaluate.batched_metrics(x,ql[sl],gl,mk,pk)
                if i%2048==0:
                    ref=evaluate.evaluate_batch([(x[0],ql[i])],gl,mk,pk)
                    assert (ref[0]-val[0]).abs().max()<1e-6
            hist[n].append(val)
            if n in control:top[n].append(x.argmax(1))
        if i%4096==0:print(phase,split,i,flush=True)
    a={n:torch.cat(v).numpy() for n,v in hist.items()}
    ranks={n:torch.cat(v).numpy() for n,v in top.items()}
    hubs={n:{"unique_top1_photos":len(np.unique(v)),"most_frequent_top1_class":classes[int(np.bincount(gl.numpy()[v]).argmax())],
        "top1_most_frequent_class_fraction":float(np.bincount(gl.numpy()[v]).max()/len(v))} for n,v in ranks.items()}
    file=OUT/f"{phase}-{split}.npz";np.savez_compressed(file,**a,query_index=idx,class_id=ql.numpy(),
        **{"top1_"+n:v for n,v in ranks.items()})
    vals={n:(v.mean(0,dtype=np.float64)*100).tolist() for n,v in a.items()}
    encode.write_json(file.with_suffix(".json"),{"sources":sources(),"scores":vals,"phase":phase,"split":split,
        "queries":len(ql),"photos":len(gl),"classes":classes,"coverage":cov,"anchors":4096,"bank":meta["bank_sha256"],
        "seed":42,"k":16,"beta":30,"hub_diagnostics":hubs,"npz_sha256":encode.sha(file),"b1_replay_error":err,
        "hardware":torch.cuda.get_device_name(),"seconds":time.monotonic()-start})
    print(split,sorted([(round(v[0],3),n) for n,v in vals.items()],reverse=True)[:7],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--split",choices=SPLITS)
    p.add_argument("--phase",choices=("pilot","full"),default="pilot");p.add_argument("--shortlist",action="store_true")
    a=p.parse_args()
    if a.shortlist:select()
    else:run(a.split,a.phase)
