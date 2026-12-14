"""Which side benefits from the delayed patch read? Keep the seen reference frame as a separate factor."""

import argparse
from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.early_write_ablation import study as prior
from tf_sbir import single_noun

data, common, pilot = prior.data, prior.common, prior.pilot
BRANCH = "research/query-domain-intervention"
PLAN = ("Test if the previous effect is driven by photo-side change, sketch-side change, "
        "or reference normalization. All eight configurations use the same frame on both sides. "
        "The dictionary, covariance, and B1 are fixed. No candidate selection.")


def sources():
    return {**prior.sources(),**common.sources(Path(__file__))}


def frames(features, n):
    # Input order is anchors, pilot sketches, official gallery.
    x = [features[name] for name in ("observed","withheld")]
    y = {}
    for i, ref in enumerate(x):
        mu, white, _ = single_noun.geometry(ref[:4096].cpu())
        for j, v in enumerate(x):
            z = F.normalize((v[4096:]-mu) @ white)
            y[i,j] = z[:n], z[n:]
    return y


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
    x = frames(feat,n)
    arrays = dict(class_id=ql.numpy(),source_id=src.cpu().numpy(),query_index=ids)
    for j,site in enumerate(("sketch","photo")):
        arrays[site+"_cosine"] = torch.stack([
            F.cosine_similarity(x[i,0][j],x[i,1][j]) for i in range(2)],1).cpu().numpy()
    hist,results = defaultdict(list),{}
    for i in range(0,n,64):
        sl = slice(i,i+64)
        t,_,word,like = common.similarities(q,g,cov,sl)
        for sketch,photo,ref in product((0,1),repeat=3):
            v = x[ref,sketch][0][sl] @ x[ref,photo][1].T
            for role,score in (("visual",v),("combined",word*(((t+v)/2)*like))):
                vals = data.metric(score,ql[sl],gl,split,canonical=i==0)
                diag = pilot.origin.rows(score,src[sl],ql[sl].cuda(),gl.cuda()).cpu()
                tag = role+f"_{sketch}{photo}{ref}"
                hist[tag].append(torch.cat((vals,diag),1))
        if i%256==0:
            print("eval",i,flush=True)
    for key, rows in hist.items():
        z = arrays[key] = torch.cat(rows).numpy()
        results[key] = prior.summarize(z)
        print(key, results[key],flush=True)
    f = data.OUT/f"domain-{split}.npz"
    np.savez_compressed(f,**arrays)
    data.encode.write_json(f.with_suffix(".json"),dict(split=split,seed=42,classes=classes,queries=len(all_ql),
        photos=len(gl),coverage=coverage,pilot=n,sources=sources(),branch=BRANCH,commit=commit,anchors=4096,
        bank=digest,b1_error=err,replay=replay,peak=peak,device=torch.cuda.get_device_name(),results=results,
        order=("sketch","photo","reference"),columns=("AP","P",*pilot.origin.SINGLES),plan=PLAN,
        npz_sha256=data.encode.sha(f)))


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split",choices=data.SPLITS)
    p.add_argument("commit")
    args = p.parse_args()
    run(args.split,args.commit)
