"""Is an image-independent position shift sufficient to reproduce the radial effects?"""

import argparse
from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.static_patch_read import study as prior
from tf_sbir import spatial_prior_test as order
from tf_sbir import single_noun
from experiments.last_query_specificity import study as batches

data, common, pilot = prior.data, prior.common, prior.pilot
BRANCH = "research/spatial-prior-test"
PLAN = ("Compare the full radial log-odds change to its fixed average from seen photos and "
        "its per-image residual. Also cross these two changes and within-ring conditionals in "
        "all eight combinations. Full position shift as control. No selection or tuning.")


def sources():
    return {**prior.sources(),**batches.sources(),**common.sources(data.ROOT/"tf_sbir/paired_patch_support.py",data.ROOT/"tf_sbir/static_spatial_bias.py"),**common.sources(Path(__file__),Path(order.__file__))}


def frames(reader,rows,n):
    bank = prior.model.filters(reader)
    groups = order.membership("cuda")[0]
    center = torch.zeros(2,12,49,device="cuda",dtype=torch.double)
    for pixels in batches.batches(rows[:4096]):
        logits = order.logits(reader,pixels,bank)[2]
        center += order.differences(logits,groups).double().sum(1)
    center = (center/4096).float()
    moments = []
    blocks,stats,errors = [],[],[]
    for j,pixels in enumerate(batches.batches(rows)):
        feat,aux,err,diag = order.compare(reader,pixels,bank,groups,center)
        moments.append(diag)
        errors.append(err)
        blocks.append(feat)
        stats.append(aux)
        if j%96==0:
            print("features",j,flush=True)
    summary = torch.cat(stats)
    assert torch.isfinite(summary).all() and len(summary)==len(rows)
    peak = float(torch.stack(errors).max())
    assert peak<1e-5
    x = torch.cat(blocks,1)
    assert torch.isfinite(x).all()
    y = {}
    for name,ref in zip(order.KEYS,x,strict=True):
        mu,white,_ = single_noun.geometry(ref[:4096].cpu())
        z = F.normalize((ref[4096:]-mu) @ white)
        y[name] = z[:n],z[n:]
    return y,summary[4096:],peak,torch.cat(moments).cpu().numpy(),center.cpu().numpy()


@torch.inference_mode()
def run(split, commit):
    data.setup()
    q,g,ql,gl,paths,classes,coverage,ids,meta,err,cov = common.prepare(split, "pilot")
    bank,digest = common.capture.reference()
    assert meta["bank_sha256"]==digest
    reader = common.capture.reader()
    memory = single_noun.NounMatch(data.ROOT/"baselines/text601_k8_sum",bank)
    fiber = pilot.cross.Fiber(reader)
    a,_ = pilot.routes.tables(fiber,memory,q,memory.draw,"source","exchange")
    b,_ = pilot.routes.tables(fiber,memory,g,memory.photo,"target","exchange")
    sketches = [paths["sketch"][i] for i in ids]
    votes,replay = pilot.lexical.pool(q,sketches,reader,fiber,memory)
    q["t"],q["lex"] = a["t"],votes[pilot.full.PRIMARY]
    g["h"],g["lex"] = b["h"],b["lex"]
    all_ql = data.evaluate.load_split(pilot.reference.CACHE,split)[2]
    src = pilot.origin.previous.original.match(paths,all_ql,gl)[ids]
    rows = data.evaluate.read(pilot.reference.CACHE/"seen/rows.json")
    ref = pilot.reference.bank
    anchors = [p for p in rows if p.split("/")[1]=="photo"]
    assert data.encode.rows_digest(rows)==ref.SEEN and len(anchors)==4096
    assert [ref.row_id(p) for p in anchors]==bank["ids"]
    n = len(ql)
    x,stats,peak,moments,center = frames(reader,anchors+sketches+paths["photo"],n)
    arrays = dict(moments=moments,center=center,class_id=ql.numpy(),source_id=src.cpu().numpy(),query_index=ids)
    hist,results = defaultdict(list),{}
    for i in range(0,n,64):
        sl = slice(i,i+64)
        t,_,word,like = common.similarities(q,g,cov,sl)
        for j,name in enumerate(order.KEYS):
            v = x[name][0][sl] @ x[name][1].T
            detail = stats[:n,0][sl] @ stats[n:,j+1].T
            hist["layout_"+name].append(pilot.origin.rows(detail,src[sl],ql[sl].cuda(),gl.cuda()).cpu())
            for role,score in (("visual",v),("combined",word*(((t+v)/2)*like))):
                vals = data.metric(score,ql[sl],gl,split,canonical=i==0)
                diag = pilot.origin.rows(score,src[sl],ql[sl].cuda(),gl.cuda()).cpu()
                tag = role+"_"+name
                hist[tag].append(torch.cat((vals,diag),1))
        if i%256==0:
            print("eval",i,flush=True)
    for key, rows in hist.items():
        z = arrays[key] = torch.cat(rows).numpy()
        results[key] = dict(mean=z.mean(0,dtype=float).tolist()) if key.startswith("layout_") else prior.summarize(z)
        print(key, results[key],flush=True)
    f = data.OUT/f"prior-{split}.npz"
    np.savez_compressed(f,**arrays)
    data.encode.write_json(f.with_suffix(".json"),dict(split=split,seed=42,classes=classes,queries=len(all_ql),
        photos=len(gl),coverage=coverage,pilot=n,sources=sources(),branch=BRANCH,commit=commit,anchors=4096,
        bank=digest,b1_error=err,replay=replay,stats=order.STATS,peak=peak,device=torch.cuda.get_device_name(),results=results,
        order=order.KEYS,columns=("AP","P",*pilot.origin.SINGLES),plan=PLAN,
        npz_sha256=data.encode.sha(f)))


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split",choices=data.SPLITS)
    p.add_argument("commit")
    args = p.parse_args()
    run(args.split,args.commit)
