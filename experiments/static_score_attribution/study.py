"""Factorial comparison between the simple B1/static baseline and the locked combined score."""

import argparse
from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.static_patch_read import study as prior
from tf_sbir import single_noun

data, common, pilot = prior.data, prior.common, prior.pilot
BRANCH = "research/static-score-attribution"
PLAN = ("Cross exactly four changes from the reference-free static control to the full method. "
        "Measure lexical evidence, text geometry, visual reference normalization and covariance "
        "in all 24 insertion orders. Hold the image encoder and static patch filters fixed. "
        "Attribution only, no picking among the subsets or changing TU.")


def sources():
    return {**prior.sources(),**common.sources(Path(__file__))}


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
    feat,peak = prior.extract(reader, anchors+sketches+paths["photo"])
    n = len(ql)
    raw = feat["static"][4096:]
    mu,white,_ = single_noun.geometry(feat["static"][:4096].cpu())
    seen = F.normalize((raw-mu) @ white)
    clean = data.base.historical()(memory.b1,q["u"],601,30)
    direct = (100*(q["u"] @ memory.draw.T)).softmax(1)
    targets = (100*(g["u"] @ memory.photo.T)).softmax(1)
    arrays = dict(class_id=ql.numpy(),source_id=src.cpu().numpy(),query_index=ids)
    hist,results = defaultdict(list),{}
    for i in range(0,n,64):
        sl = slice(i,i+64)
        t,_,word,like = common.similarities(q,g,cov,sl)
        visual = (raw[:n][sl] @ raw[n:].T, seen[:n][sl] @ seen[n:].T)
        text = (clean[sl] @ g["u"].T,t)
        lexical = (direct[sl] @ targets.T,word)
        for l,t_id,v,c in product((0,1),repeat=4):
            geom = (text[t_id]+visual[v])/2
            score = lexical[l]*(geom*like if c else geom)
            vals = data.metric(score,ql[sl],gl,split,canonical=i==0)
            diag = pilot.origin.rows(score,src[sl],ql[sl].cuda(),gl.cuda()).cpu()
            hist[f"score_{l}{t_id}{v}{c}"].append(torch.cat((vals,diag),1))
        if i%256==0:
            print("eval",i,flush=True)
    for key, rows in hist.items():
        z = arrays[key] = torch.cat(rows).numpy()
        results[key] = prior.summarize(z)
        print(key, results[key],flush=True)
    f = data.OUT/f"score-{split}.npz"
    np.savez_compressed(f,**arrays)
    data.encode.write_json(f.with_suffix(".json"),dict(split=split,seed=42,classes=classes,queries=len(all_ql),
        photos=len(gl),coverage=coverage,pilot=n,sources=sources(),branch=BRANCH,commit=commit,anchors=4096,
        bank=digest,b1_error=err,replay=replay,peak=peak,device=torch.cuda.get_device_name(),results=results,
        order=("lexical","text","visual","covariance"),columns=("AP","P",*pilot.origin.SINGLES),plan=PLAN,
        npz_sha256=data.encode.sha(f)))


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split",choices=data.SPLITS)
    p.add_argument("commit")
    args = p.parse_args()
    run(args.split,args.commit)
