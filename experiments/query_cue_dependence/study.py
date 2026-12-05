"""One latent noun versus two independent noun draws using matched word and geometry marginals."""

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
from tf_sbir import single_noun
from tf_sbir.text_visual_fusion import check_file


ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"results"
CACHE=Path("/kaggle/working/text-query-visual-fusion/run")
REF=Path("/kaggle/working/fixed-photo-reference-sbir/results-standard-rows")
SPLITS=("sketchy_1","sketchy_2","tuberlin")
ARMS=[p+"/"+m+"/single" for p in ("b1","raw") for m in ("native","dual")]


def sources():
    return {p:encode.sha(ROOT/p) for p in ("experiments/query_cue_dependence/study.py","tf_sbir/single_noun.py",
        "tf_sbir/text_visual_fusion.py","tf_sbir/metrics.py","experiments/text_visual_fusion/evaluate.py",
        "docs/results/beta30-text-baseline-v1/reference_query.py")}


def historical():
    f=ROOT/"docs/results/beta30-text-baseline-v1/reference_query.py"
    check_file(f,protocol.REFERENCE_SHA)
    fn=next(n for n in ast.parse(f.read_bytes()).body if isinstance(n,ast.FunctionDef) and n.name=="query")
    env={"torch":torch,"normalize":F.normalize};exec(compile(ast.Module(body=[fn],type_ignores=[]),str(f),"exec"),env)
    return env["query"]


def prepare(split,phase,k,beta):
    meta=evaluate.read(REF/"anchors.json");bank=REF/"anchors.pt"
    assert meta["original"]==meta["rows"]==4096 and meta["rows_excluded"]==0 and encode.sha(bank)==meta["bank_sha256"]
    mem=torch.load(bank,mmap=True,weights_only=True)
    assert len(mem["ids"])==4096
    m=single_noun.NounMatch(ROOT/"baselines/text601_k8_sum",mem)
    q,g,ql,gl,paths,classes,cov=evaluate.load_split(CACHE,split)
    groups=defaultdict(list)
    for i,p in enumerate(paths["sketch"]):groups[p.split("/")[2]].append(i)
    idx=np.sort([i for ids in groups.values() for i in sorted(ids,key=lambda j:hashlib.sha256(
        ("latent-42/"+paths["sketch"][j]).encode()).digest())[:32]]) if phase=="pilot" else np.arange(len(ql))
    q={n:x[idx] for n,x in q.items()};ql=ql[idx]
    def read(data,role):
        out=defaultdict(list)
        for i in range(0,len(data["native"]),128):
            for n,x in m.read(data["native"][i:i+128],data["patch"][i:i+128],role,k,beta).items():out[n].append(x)
        return {n:torch.cat(v) for n,v in out.items()}
    qr=read(q,"sketch");gr=read(g,"photo")
    replay=historical()(m.b1,q["native"],k,beta)
    err=float((qr["b1_unit"]-replay).abs().max());assert err<2e-6;qr["b1_unit"]=replay
    return qr,gr,ql,gl,paths,classes,cov,idx,meta,err


def select():
    files=[OUT/f"pilot-{s}.json" for s in SPLITS[:2]]
    rs=[evaluate.read(p) for p in files]
    assert all(v["sources"]==sources() for v in rs)
    vals={n:np.mean([r["scores"][n] for r in rs],axis=0).tolist() for n in ARMS}
    selected=[max([n for n in ARMS if n.startswith(p+"/")],key=lambda n:tuple(vals[n])) for p in ("raw","b1")]
    encode.write_json(OUT/"shortlist.json",{"sources":sources(),"candidates":selected,"scores":vals,
        "inputs":[encode.sha(p) for p in files]})
    print(selected,vals,flush=True)


def ci(a,b,labels):
    classes,codes=np.unique(labels,return_inverse=True);counts=np.bincount(codes)
    sums=np.bincount(codes,weights=100*(a.astype(float)-b))
    ids=np.random.default_rng(42).integers(len(classes),size=(5000,len(classes)))
    return np.quantile(sums[ids].sum(1)/counts[ids].sum(1),[.025,.975]).tolist()


@torch.inference_mode()
def run(split,phase):
    start=time.monotonic();torch.set_num_threads(1);torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    k,beta=601,10
    if split=="tuberlin":
        lock=evaluate.read(OUT/"decision.json");assert lock["sources"]==sources() and phase=="full";selected=lock["candidates"]
    elif phase=="full":
        lock=evaluate.read(OUT/"shortlist.json");assert lock["sources"]==sources();selected=lock["candidates"]
    else:selected=None
    q,g,ql,gl,paths,classes,cov,idx,meta,err=prepare(split,phase,k,beta)
    mk,pk=(200,200) if split=="sketchy_2" else (0,100)
    hist=defaultdict(list);extremes=defaultdict(float)
    for i in range(0,len(ql),64):
        sl=slice(i,i+64);mats=single_noun.score(q,g,sl)
        if selected is None:
            names=[n for n in mats if not n.endswith(("/single_text","/two_text","/gate"))]
        else:
            names=list(dict.fromkeys(["baseline1","white_b1","observed","words","old_geometry",*selected,
                *[n.rsplit("/",1)[0]+"/"+suffix for n in selected for suffix in ("two","single_text","two_text","wrong_covariance","gate")]]))
        for n in names:
            raw=mats[n];extremes[n]=max(extremes[n],float(raw.abs().max()))
            # Keep the official metric's rescaling and clipping from flattening
            # unbounded covariance controls. This fixed increasing map preserves score order.
            x=(raw/(1+raw.abs()) if "/" in n else raw).cpu()
            if phase=="full" and (n=="observed" or n=="baseline1" or split=="tuberlin" and n==lock["primary"]):
                v=evaluate.evaluate_batch(list(zip(x,ql[sl],strict=True)),gl,mk,pk)
            else:
                v=evaluate.batched_metrics(x,ql[sl],gl,mk,pk)
                if i%2048==0:
                    actual=evaluate.evaluate_batch([(x[0],ql[i])],gl,mk,pk);assert (v[0]-actual[0]).abs().max()<1e-6
            hist[n].append(v)
        if i%4096==0:print(split,phase,i,flush=True)
    a={n:torch.cat(v).numpy() for n,v in hist.items()}
    f=OUT/f"{phase}-{split}.npz";np.savez_compressed(f,**a,query_index=idx,class_id=ql.numpy())
    vals={n:(v.mean(0,dtype=np.float64)*100).tolist() for n,v in a.items()}
    controls={n:ci(a[n][:,0],a[n.replace("/single","/two")][:,0],ql.numpy()) for n in a if n.endswith("/single")}
    encode.write_json(f.with_suffix(".json"),{"sources":sources(),"scores":vals,"phase":phase,"split":split,
        "queries":len(ql),"photos":len(gl),"classes":classes,"coverage":cov,"k":k,"beta":beta,"seed":42,
        "anchors":4096,"bank":meta["bank_sha256"],"npz_sha256":encode.sha(f),"b1_replay_error":err,
        "single_minus_two_95ci":controls,"max_abs_raw_scores":dict(extremes),"hardware":torch.cuda.get_device_name(),
        "seconds":time.monotonic()-start})
    print(split,sorted([(round(v[0],3),n) for n,v in vals.items()],reverse=True)[:7],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--shortlist",action="store_true")
    p.add_argument("--split",choices=SPLITS);p.add_argument("--phase",choices=("pilot","full"),default="pilot")
    a=p.parse_args()
    if a.shortlist:select()
    else:run(a.split,a.phase)
