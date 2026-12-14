"""Measure which ranking changes come from finite precision at the official score transform."""

import argparse
from pathlib import Path

import numpy as np
import torch

from experiments.location_change_evidence import study

data=study.data
common=study.common


def ordinary(x,ql,gl,mk,pk):
    return data.evaluate.evaluate_batch(list(zip(x.cpu(),ql,strict=True)),gl,mk,pk)


def raw_ranks(scores,ql,gl,mk,pk):
    # Diagnostic order before adding 1. Official results always come from ordinary().
    order=scores.cpu().double().topk(mk or len(gl),dim=1).indices
    relevant=gl[order]==ql[:,None]
    precisions=relevant.cumsum(1).double()/torch.arange(1,order.size(1)+1).double()
    ap=(precisions*relevant).sum(1)/relevant.sum(1).clamp_min(1)
    return torch.stack([ap,precisions[:,pk-1]],1)


@torch.inference_mode()
def run(split,commit):
    data.setup()
    f=data.OUT/f"pilot-{split}.json"
    pilot=data.evaluate.read(f)
    assert pilot["sources"]==study.sources() and pilot["npz_sha256"]==data.encode.sha(f.with_suffix(".npz"))
    q,g,ql,gl,paths,classes,coverage,_,meta,err,cov=common.prepare(split,"full")
    idx=study.probe.pilot(paths["sketch"])
    reader=common.capture.reader()
    memory=study.NounMatch(data.ROOT/"baselines/text601_k8_sum",common.capture.reference()[0])
    fiber=study.Fiber(reader)
    b,_=study.routes.tables(fiber,memory,g,memory.photo,"target","exchange")
    mu=torch.tensor(study.CLIP_MEAN,device="cuda")[:,None,None]
    sd=torch.tensor(study.CLIP_STD,device="cuda")[:,None,None]
    pixels=data.encode.Pixels(common.capture.CACHE/"pixels",[paths["sketch"][i] for i in idx])
    mk,pk=(200,200) if split=="sketchy_2" else (0,100)
    pos=0
    hist=study.defaultdict(list)
    for raw in study.threaded_batches(pixels,32,2,True):
        ids=idx[pos:pos+len(raw)]
        pixel=raw.cuda(non_blocking=True).permute(0,3,1,2).contiguous().float()/255
        _,u,delta,val,_=study.evidence.decompose(reader,(pixel-mu)/sd)
        v,_=study.routes.candidate(fiber,q["c"][ids],q["m"][ids],"exchange")
        prior=memory.prior(v,601,10).float()
        channel,_,_=study.model.assignment(u,delta,val,memory.draw)
        out,_=study.local.method.local(u,v,prior,delta,val,memory.draw)
        p=out["agree_first_before"]
        _,vis,_,like=common.similarities(q,g,cov,ids)
        point=torch.nn.functional.normalize(memory.prior(v,601,30).float()@memory.dual_atoms)
        geom=((point@b["h"].T+vis)/2)*like
        y=b["lex"]
        base=(p@y.T)*geom
        budget=study.factor.split(p,y)[2]
        cost=study.model.penalty(p,y,channel)
        for name,z in (("base",base),("full_cost",base*(-budget.float()).exp()),
                       ("spatial",base*(-cost.clamp_min(0)).exp())):
            official=ordinary(z,ql[ids],gl,mk,pk)
            direct=raw_ranks(z,ql[ids],gl,mk,pk)
            ties=(((z+1.)*.5)==.5).double().mean(1).cpu()
            hist[name].append(torch.cat([official,direct,ties[:,None]],1))
        pos+=len(raw)
    report={}
    arrays={}
    with np.load(f.with_suffix(".npz")) as old:
        for name,t in hist.items():
            arrays[name]=a=torch.cat(t).numpy()
            replay=float(np.max(abs(a[:,:2]-old[name][:,:2])))
            assert replay<1e-5,replay
            report[name]=dict(means=a.mean(0).tolist(),missed=[int((a[:,j]==0).sum()) for j in (1,3)],
                              replay=replay)
            print(name,report[name],flush=True)
    result=data.OUT/f"precision-{split}.npz"
    np.savez_compressed(result,query_index=idx,class_id=ql[idx].numpy(),**arrays)
    data.encode.write_json(result.with_suffix(".json"),dict(queries=len(idx),photos=len(gl),split=split,
        classes=classes,coverage=coverage,bank=meta["bank_sha256"],sources={**study.sources(),**common.sources(Path(__file__))},
        seed=42,device=torch.cuda.get_device_name(),branch=study.BRANCH,commit=commit,results=report,
        reference=data.encode.sha(f),columns=("AP","P","direct_AP","direct_P","fraction_round_to_half"),
        label_diagnostic=True,npz_sha256=data.encode.sha(result)))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("split",choices=data.SPLITS)
    p.add_argument("commit")
    args=p.parse_args()
    run(args.split,args.commit)
