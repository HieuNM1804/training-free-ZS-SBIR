"""Isolate correlative attention, the magnitude of the attention update, and object pooling."""

import argparse
from collections import defaultdict
import hashlib
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from experiments.dense_object_readout import encode as dense
from experiments.text_visual_fusion import encode,evaluate
from tf_sbir.text_visual_fusion import TextQuery


ROOT=dense.ROOT
OUT=ROOT/"results"
SPLITS=("sketchy_1","sketchy_2","tuberlin")
POOLS=("qk_object","gain_object","csa_object","csa_cls","csa_uniform","attention_only")


def sources():
    return {p:encode.sha(ROOT/p) for p in ("experiments/dense_object_readout/study.py",
        "experiments/dense_object_readout/encode.py","tf_sbir/dense_object.py","tf_sbir/text_visual_fusion.py",
        "experiments/text_visual_fusion/evaluate.py","experiments/text_visual_fusion/encode.py","tf_sbir/metrics.py")}


def read(paths,through):
    positions=defaultdict(list)
    for i,p in enumerate(paths):
        positions[p].append(i)
    data={}
    filled=set()
    for n in range(through):
        rows=evaluate.read(dense.CACHE/f"chunk-{n:04}.json")
        ids=[(i,j) for i,p in enumerate(rows) for j in positions.get(p,())]
        if not ids:
            continue
        file=dense.DATA/f"{n:04}.pt"
        until=time.monotonic()+1800
        while not file.exists() and time.monotonic()<until:
            time.sleep(2)
        cache=torch.load(file,mmap=True,weights_only=True)
        assert tuple(cache["signature"])==(encode.rows_digest(rows),dense.signature())
        src,dst=map(list,zip(*ids))
        assert filled.isdisjoint(dst)
        filled.update(dst)
        for k,v in cache["fields"].items():
            if k not in data:
                data[k]=torch.empty((len(paths),v.shape[1]),dtype=torch.float16)
            data[k][dst]=v[src]
    assert len(filled)==len(paths)
    for k in data:
        data[k]=F.normalize(data[k].cuda().float(),p=1 if k.endswith("_mass") else 2,dim=1)
    return data


def scores(q,g,t,sl):
    dot=lambda k:q[k][sl]@g[k].T
    b=t[sl]@g["native"].T
    v=dot("patch")
    w=dot("p")
    old=.75*b+.25*v
    results={"baseline1":b,"previous":old,"public_word_factor":w*old,"words_only":w}
    for key in POOLS:
        visual=dot(key)
        results[key+"/image"]=visual
        results[key+"/b1"]=.75*b+.25*visual
        results[key+"/words"]=w*results[key+"/b1"]
    for key in ("qk_mass","csa_mass"):
        pq=q[key][sl]@g["p"].T
        pg=q["p"][sl]@g[key].T
        common=dot(key)
        results[key+"/photo"]=pg*old
        results[key+"/sketch"]=pq*old
        results[key+"/both"]=common*old
        results[key+"/alone"]=common
    return results


def select():
    files=[OUT/f"pilot-{s}.json" for s in SPLITS[:2]]
    records=[evaluate.read(f) for f in files]
    assert all(p["sources"]==sources() for p in records)
    groups={"visual":[k+"/b1" for k in ("csa_cls","csa_object","csa_uniform","attention_only")],
        "with_words":[k+"/words" for k in ("csa_cls","csa_object","csa_uniform","attention_only")],
        "local_names":["csa_mass/"+k for k in ("sketch","photo","both")]}
    means={n:np.mean([r["scores"][n] for r in records],axis=0).tolist() for ns in groups.values() for n in ns}
    best={k:max(v,key=lambda n:tuple(means[n])) for k,v in groups.items()}
    encode.write_json(OUT/"shortlist.json",{"sources":sources(),"scores":means,"by_family":best,
        "candidates":["previous","public_word_factor",*best.values()],"inputs":[encode.sha(p) for p in files]})
    print(best,flush=True)


@torch.inference_mode()
def run(split,phase):
    started=time.monotonic()
    torch.set_num_threads(1)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    if split=="tuberlin":
        lock=evaluate.read(OUT/"decision.json")
        assert lock["sources"]==sources() and phase=="full"
        selected=lock["candidates"]
    elif phase=="full":
        lock=evaluate.read(OUT/"shortlist.json")
        assert lock["sources"]==sources()
        selected=lock["candidates"]
    else:
        selected=None
    q,g,ql,gl,paths,classes,cov=evaluate.load_split(dense.CACHE,split)
    groups=defaultdict(list)
    for i,p in enumerate(paths["sketch"]):
        groups[p.split("/")[2]].append(i)
    if phase=="pilot":
        idx=np.sort([i for ids in groups.values() for i in sorted(ids,key=lambda j:hashlib.sha256(
            ("latent-42/"+paths["sketch"][j]).encode()).digest())[:32]])
    else:
        idx=np.arange(len(ql))
    q={k:v[idx] for k,v in q.items()}
    ql=ql[idx]
    through=evaluate.read(dense.CACHE/split/"ready.json")["through_chunk"]
    q.update(read([paths["sketch"][i] for i in idx],through))
    g.update(read(paths["photo"],through))
    bank=torch.load(dense.ASSETS/"raw-text-bank.pt",weights_only=True,map_location="cuda")
    q["p"]=(100*(q["native"]@F.normalize(bank["source"].float(),dim=1).T)).softmax(1)
    g["p"]=(100*(g["native"]@F.normalize(bank["target"].float(),dim=1).T)).softmax(1)
    text=TextQuery(dense.ASSETS/"constants.pt")
    t=torch.cat([text.describe(x)[0] for x in q["native"].split(256)])
    replay=evaluate.reference_check(text,q["native"],t)
    hist=defaultdict(list)
    mk,pk=(200,200) if split=="sketchy_2" else (0,100)
    for i in range(0,len(t),64):
        sl=slice(i,i+64)
        batch=scores(q,g,t,sl)
        names=list(batch) if selected is None else list(dict.fromkeys(["baseline1","previous","public_word_factor",
            "words_only","qk_object/b1","gain_object/b1","csa_object/b1","csa_cls/b1","csa_mass/alone",
            "qk_mass/both",*selected,*[n.split("/")[0]+"/image" for n in selected if n.endswith(("/b1","/words"))]]))
        for n in names:
            x=batch[n].cpu()
            if phase=="full" and (n=="baseline1" or split=="tuberlin" and n==lock["primary"]):
                val=evaluate.evaluate_batch(list(zip(x,ql[sl],strict=True)),gl,mk,pk)
            else:
                val=evaluate.batched_metrics(x,ql[sl],gl,mk,pk)
                if i==0:
                    check=evaluate.evaluate_batch([(x[0],ql[0])],gl,mk,pk)
                    assert (val[0]-check[0]).abs().max()<1e-6
            hist[n].append(val)
        if i%4096==0:
            print(phase,split,i,flush=True)
    arr={k:torch.cat(v).numpy() for k,v in hist.items()}
    file=OUT/f"{phase}-{split}.npz"
    np.savez_compressed(file,**arr,query_index=idx,class_id=ql.numpy())
    means={k:(v.mean(0,dtype=np.float64)*100).tolist() for k,v in arr.items()}
    encode.write_json(file.with_suffix(".json"),{"sources":sources(),"phase":phase,"split":split,"coverage":cov,
        "queries":len(idx),"photos":len(gl),"classes":classes,"scores":means,"seed":42,"npz_sha256":encode.sha(file),
        "hardware":torch.cuda.get_device_name(),"b1_replay_error":replay,"seconds":time.monotonic()-started})
    print(phase,split,sorted([(round(v[0],3),k) for k,v in means.items()],reverse=True)[:7],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--phase",choices=("pilot","full"),default="pilot")
    p.add_argument("--split",choices=SPLITS)
    p.add_argument("--shortlist",action="store_true")
    a=p.parse_args()
    if a.shortlist:select()
    else:run(a.split,a.phase)
