"""Independent canonical pixel replay and optional transfer after a hashed two-split decision."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from experiments.static_patch_read import study
from experiments.layernorm_fiber import independent
from tf_sbir import static_patch_retrieval as api
from tf_sbir import local_agreement_retrieval, reflected_retrieval
from tf_sbir.data import CLIP_MEAN, CLIP_STD, threaded_batches

data = study.data
cache = study.pilot.reference.CACHE
LOCK = data.OUT/"transfer-lock.json"
EARLIER = {"sketchy_1":"c6ba3663510cb575901bbd7cdef7cf7a38d1269e15feca5a194e0d57e598d35b",
           "sketchy_2":"30006df85d20b79309169f33f3402e77f227f6729ddf4c324553e85c168752b3"}


def sources():
    return {**study.sources(),**independent.sources(),**study.common.sources(
        Path(__file__), Path(api.__file__), Path(local_agreement_retrieval.__file__), Path(reflected_retrieval.__file__))}


def eligible():
    reports = []
    hashes = {}
    for s in data.SPLITS:
        f = data.OUT/f"full-{s}.json"
        m = data.evaluate.read(f)
        assert m["sources"]==study.sources() and m["plan"]==study.PLAN and m["split"]==s
        assert data.encode.sha(f.with_suffix(".npz"))==m["npz_sha256"]
        hashes[s]=data.encode.sha(f)
        previous = data.OUT.parent.parent/"early-write-ablation"/"results"/f"full-{s}.json"
        assert data.encode.sha(previous)==EARLIER[s]
        old = data.evaluate.read(previous)
        assert all(m[k]==old[k] for k in ("split","classes","coverage","queries","photos","bank"))
        reports.append((m,old))
    recall = []
    valid = True
    for m,old in reports:
        new,ref = m["results"],old["results"]
        visual = new["visual_static"]["complement"]["ap_p"][0]
        combined = new["combined_static"]["full"]
        valid &= visual>ref["visual_withheld"]["complement"]["ap_p"][0]
        valid &= combined["ap_p"][0]>max(75.,ref["combined_withheld"]["full"]["ap_p"][0])
        recall.append((combined["source"]-ref["combined_withheld"]["full"]["source"])/m["queries"])
    return bool(valid and np.mean(recall)>=0),hashes


def freeze(commit):
    valid,hashes = eligible()
    assert valid, "The original transfer criterion was not met"
    assert not LOCK.exists()
    data.encode.write_json(LOCK,dict(seed=42,method="combined_static",sources=sources(),reports=hashes,earlier=EARLIER,
        plan=study.PLAN,commit=commit,branch=study.BRANCH,config="601/10/601/30",anchors=4096))
    print("lock",data.encode.sha(LOCK),flush=True)


def batches(paths):
    mu = torch.tensor(CLIP_MEAN,device="cuda")[:,None,None]
    sd = torch.tensor(CLIP_STD,device="cuda")[:,None,None]
    x = data.encode.Pixels(cache/"pixels",paths)
    for b in threaded_batches(x,48,2,True):
        raw = b.cuda(non_blocking=True).permute(0,3,1,2).contiguous().float() / 255
        yield (raw-mu)/sd


def fixed_bank():
    rows = data.evaluate.read(cache/"seen/rows.json")
    bank = study.pilot.reference.bank
    assert data.encode.rows_digest(rows)==bank.SEEN
    paths = [p for p in rows if p.split("/")[1]=="photo"]
    start=0
    for batch in batches(paths):
        yield [bank.row_id(p) for p in paths[start:start+len(batch)]],batch
        start+=len(batch)
    assert start==len(paths)==4096


@torch.inference_mode()
def run(split,commit,lock=None):
    data.setup()
    transfer = split=="tuberlin"
    if transfer:
        valid,hashes = eligible()
        assert valid and lock==data.encode.sha(LOCK)
        frozen = data.evaluate.read(LOCK)
        assert frozen["commit"]==commit and frozen["sources"]==sources() and frozen["reports"]==hashes
    _,_,ql,gl,paths,classes,coverage = data.evaluate.load_split(cache,split)
    ck = next(Path("/kaggle/input/datasets/nguynminhhiuu/clipvit32").rglob("ViT-B-32.pt"))
    model = api.StaticPatchRetrieval(ck,data.base.REF/"anchors.pt",fixed_bank())
    groups,errors = {},{}
    for role in ("sketch","photo"):
        rows = paths[role]
        hist = defaultdict(list)
        for j,b in enumerate(batches(rows)):
            values = model.encode(b,role)
            if j==0:
                errors[role]=independent.verify_batch(model,rows[:len(b)],role,values)
            for k,v in values.items():
                hist[k].append(v)
            if j%128==0:
                print(role,j,errors,flush=True)
        groups[role] = {k:torch.cat(v) for k,v in hist.items()}
        assert all(len(v)==len(rows) and torch.isfinite(v).all() for v in groups[role].values())
    assert not any(p.requires_grad or p.grad is not None for p in model.reader.visual.parameters())
    q,g = groups["sketch"],groups["photo"]
    metric = (200,200) if split=="sketchy_2" else (0,100)
    hist = defaultdict(list)
    arrays = dict(class_id=ql.numpy(),query_index=np.arange(len(ql)))
    if not transfer:
        src = study.pilot.origin.previous.original.match(paths,ql,gl)
        arrays["source_id"]=src.cpu().numpy()
    for i in range(0,len(ql),64):
        sl=slice(i,i+64)
        query = {k:v[sl] for k,v in q.items()}
        for key,desc in (("original","original_visual"),("static","visual")):
            score = model.scores(dict(query,visual=query[desc]),dict(g,visual=g[desc]))
            ap = data.evaluate.evaluate_batch(list(zip(score.cpu(),ql[sl],strict=True)),gl,*metric)
            if not transfer:
                diag = study.pilot.origin.rows(score,src[sl],ql[sl].cuda(),gl.cuda()).cpu()
                ap = torch.cat((ap,diag),1)
            hist["combined_"+key].append(ap)
        if i%2048==0:
            print("evaluated",i,flush=True)
    results = {}
    for name,vs in hist.items():
        x = arrays[name]=torch.cat(vs).numpy()
        results[name]=dict(ap_p=(100*x[:,:2].mean(0,dtype=float)).tolist(),misses=int((x[:,1]==0).sum()))
        if not transfer:
            results[name].update(source=int((x[:,-2]<11).sum()), within=int((x[:,-3]<11).sum()))
        print(name,results[name],flush=True)
    f = data.OUT/f"replay-{split}.npz"
    np.savez_compressed(f,**arrays)
    data.encode.write_json(f.with_suffix(".json"),dict(split=split,queries=len(ql),photos=len(gl),classes=classes,
        coverage=coverage,seed=42,branch=study.BRANCH,commit=commit,bank=reflected_retrieval.BANK_SHA,anchors=4096,
        device=torch.cuda.get_device_name(),errors=errors,results=results,sources=sources(),lock=lock,
        npz_sha256=data.encode.sha(f)))


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split",choices=(*data.SPLITS,"freeze","tuberlin"))
    p.add_argument("commit")
    p.add_argument("--lock")
    args = p.parse_args()
    if args.split=="freeze":
        freeze(args.commit)
    else:
        run(args.split,args.commit,args.lock)
