"""Retain within-location word alternatives, discount evidence requiring a location change."""

import argparse
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch

from experiments.layernorm_fiber import common,routes
from experiments.local_lexical_agreement import study as local
from experiments.paired_domain_geometry import probe
from experiments.relation_origin import study as origin
from tf_sbir import location_change_evidence as model
from tf_sbir import patch_logit_evidence as evidence
from tf_sbir import lexical_rank_decomposition as factor
from tf_sbir.data import CLIP_MEAN,CLIP_STD,threaded_batches
from tf_sbir.layernorm_fiber import Fiber
from tf_sbir.single_noun import NounMatch


data=common.data
BRANCH="research/location-change-evidence"


def sources():
    return {**local.sources(),**origin.sources(),**common.sources(
        Path(__file__),Path(probe.__file__),Path(model.__file__),Path(factor.__file__))}


@torch.inference_mode()
def run(split,commit):
    data.setup()
    q,g,ql,gl,paths,classes,coverage,_,meta,err,cov=common.prepare(split,"full")
    src=origin.previous.original.match(paths,ql,gl)
    idx=probe.pilot(paths["sketch"])
    reader=common.capture.reader()
    memory=NounMatch(data.ROOT/"baselines/text601_k8_sum",common.capture.reference()[0])
    fiber=Fiber(reader)
    b,_=routes.tables(fiber,memory,g,memory.photo,"target","exchange")
    mu=torch.tensor(CLIP_MEAN,device="cuda")[:,None,None]
    sd=torch.tensor(CLIP_STD,device="cuda")[:,None,None]
    rows=[paths["sketch"][i] for i in idx]
    gallery=gl.cuda()
    hist=defaultdict(list)
    errors=torch.zeros(5,dtype=torch.double)
    offset=0
    for raw in threaded_batches(data.encode.Pixels(common.capture.CACHE/"pixels",rows),32,2,True):
        ids=idx[offset:offset+len(raw)]
        x=raw.cuda(non_blocking=True).permute(0,3,1,2).contiguous().float()/255
        _,u,delta,values,replay=evidence.decompose(reader,(x-mu)/sd)
        v,_=routes.candidate(fiber,q["c"][ids],q["m"][ids],"exchange")
        prior=memory.prior(v,601,10).float()
        channel,probs,mass=model.assignment(u,delta,values,memory.draw)
        shift=100*((v-u)@memory.draw.T)
        root=(prior*(shift-shift.max(1,keepdim=True).values).exp()).sqrt()
        p=torch.nn.functional.normalize((mass*probs.sqrt()).sum(1)*root,p=1,dim=1)
        existing,_=local.method.local(u,v,prior,delta,values,memory.draw)
        _,vis,_,like=common.similarities(q,g,cov,ids)
        point=torch.nn.functional.normalize(memory.prior(v,601,30).float()@memory.dual_atoms)
        geom=((point@b["h"].T+vis)/2)*like
        y=b["lex"]
        overlap=p@y.T
        _,_,budget,_=factor.split(p,y)
        score=overlap*geom
        candidates={"base":score,"full_cost":score*(-budget.float()).exp()}
        for tag,c in model.controls(channel):
            cost=model.penalty(p,y,c)
            if tag=="spatial":
                tests=torch.stack([replay,(p-existing["agree_first_before"]).abs().max(),
                    (u-q["u"][ids]).abs().max(),(-cost.min()).clamp_min(0),(cost.double()-budget).max().clamp_min(0)])
                errors=torch.maximum(errors,tests.double().cpu())
                assert errors.max()<1e-4,errors
                # Summary only. Ground truth is never used in the score.
                correct=ql[ids].cuda()[:,None]==gallery[None]
                good=score.masked_fill(~correct,-torch.inf).max(1).indices
                bad=score.masked_fill(correct,-torch.inf).max(1).indices
                loc=torch.stack([src[ids],good,bad],1)
                hist["cost"].append(torch.stack([cost.gather(1,loc),budget.gather(1,loc)],2).cpu())
            candidates[tag]=score*(-cost.clamp_min(0)).exp()
        for name,mat in candidates.items():
            assert torch.isfinite(mat).all() and mat.abs().max()<=1+1e-6
            metric=data.metric(mat,ql[ids],gl,split,canonical=offset==0)
            diag=origin.rows(mat,src[ids],ql[ids].cuda(),gallery)
            hist[name].append(torch.cat([metric,diag.cpu()],1))
        offset+=len(raw)
        if offset%256==0:
            print(offset,errors.tolist(),flush=True)
    assert offset==len(idx)
    fields={k:torch.cat(v).numpy() for k,v in hist.items()}
    results={}
    for name,a in fields.items():
        if name=="cost":
            print("cost",a.mean(0),flush=True)
            continue
        results[name]=dict(metrics=(100*a[:,:2].mean(0,dtype=float)).tolist(),
                           misses=int((a[:,1]==0).sum()),full=int((a[:,-2]<11).sum()))
        print(name,results[name],flush=True)
    out=data.OUT/f"pilot-{split}.npz"
    np.savez_compressed(out,query_index=idx,class_id=ql[idx].numpy(),source_id=src[idx].cpu().numpy(),**fields)
    data.encode.write_json(out.with_suffix(".json"),dict(split=split,classes=classes,coverage=coverage,
        queries=len(idx),photos=len(gl),bank=meta["bank_sha256"],results=results,seed=42,commit=commit,
        device=torch.cuda.get_device_name(),branch=BRANCH,sources=sources(),npz_sha256=data.encode.sha(out),
        b1_error=err,errors=errors.tolist(),columns=("AP","P",*origin.SINGLES),primary="spatial",
        rule="Advance if mean AP exceeds the unchanged score, wrong word and scrambled location controls."))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("split",choices=data.SPLITS)
    p.add_argument("commit")
    args=p.parse_args()
    run(args.split,args.commit)
