"""Factor the patch-only retrieval gain by order, weight distribution, and image domain."""

import argparse
from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.static_patch_read import study as prior
from tf_sbir import static_patch_order as order
from tf_sbir import single_noun
from experiments.last_query_specificity import study as batches

data, common, pilot = prior.data, prior.common, prior.pilot
BRANCH = "research/static-patch-order"
PLAN = ("Compare the native and initial CLS under the same patch-only softmax. Exchange exact "
        "sorted logit profiles and order per head within a single image. Also exchange centered "
        "logit norm and direction. Independently cross changes on sketch, photo and the references. "
        "Keep all other paths fixed. No selection, hyperparameter search or test-set statistics.")


def sources():
    return {**prior.sources(),**batches.sources(),**common.sources(Path(__file__),Path(order.__file__))}


def frames(reader,rows,n):
    bank = prior.model.filters(reader)
    blocks,stats = [],[]
    for j,pixels in enumerate(batches.batches(rows)):
        _,seq = prior.previous.trace(reader,pixels)
        feat,aux = order.compare(reader,seq,bank)
        blocks.append(feat)
        stats.append(aux)
        if j%96==0:
            print("features",j,flush=True)
    summary = torch.cat(stats)
    assert torch.isfinite(summary).all() and len(summary)==len(rows)
    x = torch.cat(blocks,1)
    assert torch.isfinite(x).all()
    y = {}
    for i, ref in enumerate(x):
        mu, white, _ = single_noun.geometry(ref[:4096].cpu())
        for j in (range(2) if i<2 else [i]):
            z = F.normalize((x[j,4096:]-mu) @ white)
            y[i,j] = z[:n], z[n:]
    return y,summary.cpu().numpy()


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
    x,stats = frames(reader,anchors+sketches+paths["photo"],n)
    arrays = dict(class_id=ql.numpy(),source_id=src.cpu().numpy(),query_index=ids,
                  anchor=stats[:4096],sketch=stats[4096:4096+n],photo=stats[4096+n:])
    cases = {f"{i}{j}{k}":(i,j,k) for i,j,k in product((0,1),repeat=3)}
    cases.update({k:(i,i,i) for i,k in enumerate(order.KEYS) if i>=2})
    hist,results = defaultdict(list),{}
    for i in range(0,n,64):
        sl = slice(i,i+64)
        t,_,word,like = common.similarities(q,g,cov,sl)
        for name,(sketch,photo,ref) in cases.items():
            v = x[ref,sketch][0][sl] @ x[ref,photo][1].T
            for role,score in (("visual",v),("combined",word*(((t+v)/2)*like))):
                vals = data.metric(score,ql[sl],gl,split,canonical=i==0)
                diag = pilot.origin.rows(score,src[sl],ql[sl].cuda(),gl.cuda()).cpu()
                tag = role+"_"+name
                hist[tag].append(torch.cat((vals,diag),1))
        if i%256==0:
            print("eval",i,flush=True)
    for key, rows in hist.items():
        z = arrays[key] = torch.cat(rows).numpy()
        results[key] = prior.summarize(z)
        print(key, results[key],flush=True)
    f = data.OUT/f"order-{split}.npz"
    np.savez_compressed(f,**arrays)
    data.encode.write_json(f.with_suffix(".json"),dict(split=split,seed=42,classes=classes,queries=len(all_ql),
        photos=len(gl),coverage=coverage,pilot=n,sources=sources(),branch=BRANCH,commit=commit,anchors=4096,
        bank=digest,b1_error=err,replay=replay,stats=order.STATS,device=torch.cuda.get_device_name(),results=results,
        order=("sketch","photo","reference"),columns=("AP","P",*pilot.origin.SINGLES),plan=PLAN,
        npz_sha256=data.encode.sha(f)))


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split",choices=data.SPLITS)
    p.add_argument("commit")
    args = p.parse_args()
    run(args.split,args.commit)
