"""Full Sketchy follow-up of the fixed, patch-only final read and its matched controls."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.conditional_patch_response import study as pilot
from experiments.paired_domain_geometry import probe
from tf_sbir import static_patch_read as model
from tf_sbir import last_query_specificity as previous
from tf_sbir.data import CLIP_MEAN,CLIP_STD,threaded_batches

data, common = pilot.data,pilot.common
BRANCH = "research/static-patch-read"
PLAN = ("Primary static reader uses the input CLS and normalizes only over patches. "
        "Measure conditional versus full softmax for both native and static Q. No layer selection. "
        "Hypothesis: conditional initial Q beats the previous withheld read for visual AP "
        "on both pilot complements. Transfer only if this holds, full combined AP exceeds 75 "
        "and beats the locked withheld read on each split, with no loss in equal-split mean "
        "source recall at ten. No tuning. Control conditions cannot qualify.")


def sources():
    return {**pilot.sources(), **probe.sources(), **common.sources(Path(__file__),Path(model.__file__),Path(previous.__file__))}


def extract(reader, paths):
    out = defaultdict(list)
    mu = torch.tensor(CLIP_MEAN,device="cuda")[:,None,None]
    sd = torch.tensor(CLIP_STD,device="cuda")[:,None,None]
    rows = data.encode.Pixels(pilot.reference.CACHE/"pixels",paths)
    peak = 0.
    bank = model.filters(reader)
    for i,b in enumerate(threaded_batches(rows,64,2,True)):
        x = b.cuda(non_blocking=True).permute(0,3,1,2).contiguous().float() / 255
        _,seq = previous.trace(reader,(x-mu)/sd)
        values,error = model.comparisons(reader,seq,bank)
        features = dict(zip(model.KEYS,values,strict=True))
        peak = max(peak,float(error))
        for k,v in features.items():
            out[k].append(v)
        if i%96==0:
            print("features",i,peak,flush=True)
    assert peak<1e-4
    return {k:torch.cat(v) for k,v in out.items()},peak


def prepare(split):
    q,g,cov,src,ql,gl,paths,classes,coverage,idx,meta,err,replay = pilot.cross.inputs(split)
    reader = common.capture.reader()
    bank,digest = common.capture.reference()
    assert digest==meta["bank_sha256"]
    rows = data.evaluate.read(pilot.reference.CACHE/"seen/rows.json")
    assert data.encode.rows_digest(rows)==pilot.reference.bank.SEEN
    refs = [p for p in rows if p.split("/")[1]=="photo"]
    assert len(refs)==4096 and [pilot.reference.bank.row_id(p) for p in refs]==bank["ids"]
    print("lexical ready",replay,flush=True)
    feat,peak = extract(reader,refs+paths["sketch"]+paths["photo"])
    assert not any(p.requires_grad or p.grad is not None for p in reader.visual.parameters())
    visual = {}
    for k,y in feat.items():
        assert torch.isfinite(y).all()
        mu,white,_ = pilot.single_noun.geometry(y[:4096].cpu())
        visual[k] = F.normalize((y[4096:]-mu) @ white)
    info = dict(split=split, classes=classes, queries=len(ql), photos=len(gl), coverage=coverage,
            seed=42, bank=digest, anchors=4096, b1_error=err, replay=replay, error=peak,
            device=torch.cuda.get_device_name())
    return q,g,cov,src,ql,gl,idx,paths,visual,info


def summarize(x):
    return dict(ap_p=(100*x[:,:2].mean(0,dtype=float)).tolist(), misses=int((x[:,1]==0).sum()),
                source=int((x[:,-2]<11).sum()),within=int((x[:,-3]<11).sum()))


@torch.inference_mode()
def run(split,commit):
    data.setup()
    q,g,cov,src,ql,gl,idx,paths,visual,info = prepare(split)
    n = len(ql)
    earlier = np.zeros(n,dtype=bool)
    earlier[probe.pilot(paths["sketch"])] = True
    arrays = dict(query_index=idx,class_id=ql.numpy(),source_id=src.cpu().numpy(),pilot=earlier)
    hist,results = defaultdict(list),{}
    for i in range(0,n,64):
        sl = slice(i,i+64)
        t,_,word,like = common.similarities(q,g,cov,sl)
        for key in model.KEYS:
            z = visual[key]
            v = z[:n][sl] @ z[n:].T
            for role,scores in (("visual",v),("combined",word*(((t+v)/2)*like))):
                vals = data.metric(scores,ql[sl],gl,split,canonical=i%4096==0)
                diag = pilot.origin.rows(scores,src[sl],ql[sl].cuda(),gl.cuda()).cpu()
                hist[role+"_"+key].append(torch.cat((vals,diag),1))
        if i%1024==0:
            print("scored",i,n,flush=True)
    for tag, blocks in hist.items():
        x = arrays[tag] = torch.cat(blocks).numpy()
        results[tag] = dict(full=summarize(x), complement=summarize(x[~earlier]), pilot=summarize(x[earlier]))
        print(tag,results[tag]["full"],flush=True)
    f = data.OUT/f"full-{split}.npz"
    np.savez_compressed(f,**arrays)
    data.encode.write_json(f.with_suffix(".json"),dict(**info,plan=PLAN,sources=sources(),results=results,
        branch=BRANCH,commit=commit,columns=("AP","P",*pilot.origin.SINGLES),npz_sha256=data.encode.sha(f)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split",choices=data.SPLITS)
    p.add_argument("commit")
    args = p.parse_args()
    run(args.split,args.commit)
