"""Measure image retrieval from conditional attention, without any interaction between test images."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.layernorm_fiber import common, routes
from experiments.local_lexical_agreement import study as lexical, full
from experiments.paired_domain_geometry import reference
from experiments.patch_relation_geometry import cross
from experiments.relation_origin import study as origin
from tf_sbir import conditional_patch_response as model
from tf_sbir import single_noun, successive_patch_writes
from tf_sbir.data import CLIP_MEAN, CLIP_STD, threaded_batches

data = common.data
BRANCH = "research/conditional-patch-response"
PLAN = ("Primary is the full change in the message direction. Keep original geometry, dictionary, "
        "patch pooling order and constants in the combined model. Require higher mean AP than "
        "both original and observed, both splits above 75 and no reduction in mean source top-10. "
        "Mass and position terms, withheld and raw are controls, not selection candidates.")


def sources():
    return {**cross.sources(), **reference.sources(), **origin.sources(),
            **common.sources(Path(__file__), Path(model.__file__), Path(successive_patch_writes.__file__))}


def extract(paths, reader):
    mu = torch.tensor(CLIP_MEAN,device="cuda")[:,None,None]
    sd = torch.tensor(CLIP_STD,device="cuda")[:,None,None]
    images = data.encode.Pixels(reference.CACHE/"pixels",paths)
    out = defaultdict(list)
    worst = 0.
    for i,b in enumerate(threaded_batches(images,64,2,True)):
        x = b.cuda(non_blocking=True).permute(0,3,1,2).contiguous().float() / 255
        blocks, norms, error = model.forward(reader,(x-mu)/sd)
        worst = max(worst,float(error))
        for k, v in blocks.items():
            out[k].append(v)
        out["norm"].append(norms)
        if i%80==0:
            print("extract", i, worst, flush=True)
    features = {k:torch.cat(v) for k,v in out.items()}
    assert all(len(v)==len(paths) and torch.isfinite(v).all() for v in features.values())
    assert worst < 1e-5 and (features["norm"] > 0).all()
    return features, worst


def processed(split, phase="pilot"):
    q,g,ql,gl,paths,classes,coverage,idx,meta,err,cov = common.prepare(split, phase)
    memory, digest = common.capture.reference()
    assert meta["bank_sha256"] == digest
    reader = common.capture.reader()
    nouns = single_noun.NounMatch(data.ROOT/"baselines/text601_k8_sum", memory)
    fiber = cross.Fiber(reader)
    a, _ = routes.tables(fiber,nouns,q,nouns.draw,"source","exchange")
    b, _ = routes.tables(fiber,nouns,g,nouns.photo,"target","exchange")
    sketches = [paths["sketch"][i] for i in idx]
    photo = paths["photo"]
    votes, replay = lexical.pool(q,sketches,reader,fiber,nouns)
    q["t"], q["lex"] = a["t"], votes[full.PRIMARY]
    g["h"], g["lex"] = b["h"], b["lex"]
    src = origin.previous.original.match(paths, data.evaluate.load_split(reference.CACHE,split)[2], gl)[idx]
    rows = data.evaluate.read(reference.CACHE/"seen/rows.json")
    anchors = [p for p in rows if p.split("/")[1]=="photo"]
    assert data.encode.rows_digest(rows) == reference.bank.SEEN
    assert len(anchors)==4096 and [reference.bank.row_id(p) for p in anchors]==memory["ids"]
    feat, worst = extract(anchors + sketches + photo,reader)
    assert not any(p.requires_grad or p.grad is not None for p in reader.visual.parameters())
    assert float((feat["original"][:4096]-memory["patch"].cuda()).abs().max())<1e-4
    matrices = {}
    for k in model.KEYS:
        y = feat[k]
        mu, white, _ = single_noun.geometry(y[:4096].cpu())
        matrices[k] = F.normalize((y[4096:]-mu) @ white)
    diff = float((matrices["original"]-torch.cat([q["v"],g["v"]])).abs().max())
    assert diff < 1e-4
    matrices["original"] = torch.cat([q["v"],g["v"]])
    info = dict(split=split, classes=classes, queries=coverage["sketch"]["count"], photos=len(gl),
                coverage=coverage, bank=digest, anchors=4096, b1_error=err, replay=replay,
                original_error=diff, error=worst, device=torch.cuda.get_device_name())
    return q,g,cov,ql,gl,idx,src,matrices,feat["norm"],info


@torch.inference_mode()
def run(split, commit):
    data.setup()
    q,g,cov,ql,gl,idx,src,matrices,norms,info = processed(split)
    n = len(ql)
    arrays = dict(query_index=idx, class_id=ql.numpy(), source_id=src.cpu().numpy(),
                  query_norm=norms[4096:4096+n].cpu().numpy(),
                  photo_norm=norms[4096+n:].cpu().numpy())
    hist, results = defaultdict(list), {}
    for i in range(0,n,64):
        sl = slice(i,i+64)
        t,_,overlap,like = common.similarities(q,g,cov,sl)
        for k,x in matrices.items():
            v = x[:n][sl] @ x[n:].T
            for tag,score in (("visual",v),("combined",overlap*(((t+v)/2)*like))):
                val = data.metric(score,ql[sl],gl,split,canonical=i==0)
                diag = origin.rows(score,src[sl],ql[sl].cuda(),gl.cuda()).cpu()
                hist[tag+"_"+k].append(torch.cat((val,diag),1))
        print("scored",i,flush=True)
    for k, v in hist.items():
        x = arrays[k] = torch.cat(v).numpy()
        results[k] = dict(ap_p=(100*x[:,:2].mean(0,dtype=float)).tolist(), misses=int((x[:,1]==0).sum()),
                          source=int((x[:,-2]<11).sum()), within=int((x[:,-3]<11).sum()))
        print(k,results[k],flush=True)
    f = data.OUT/f"pilot-{split}.npz"
    np.savez_compressed(f,**arrays)
    data.encode.write_json(f.with_suffix(".json"),dict(**info,pilot=n,plan=PLAN,sources=sources(),
        results=results,columns=("AP","P",*origin.SINGLES),norms=model.KEYS[:-1],seed=42,commit=commit,
        branch=BRANCH,npz_sha256=data.encode.sha(f)))


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split",choices=data.SPLITS)
    p.add_argument("commit")
    args = p.parse_args()
    run(args.split,args.commit)
