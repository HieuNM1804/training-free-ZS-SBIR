import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn.functional import cosine_similarity,normalize

HERE=Path(__file__).resolve().parent
ROOT=Path("/kaggle/working/clip-rank")
PREVIOUS=ROOT/"attainable-text-reading-v1"
sys.path.insert(0,str(PREVIOUS))
from attainable import prior,reference,source_geometry,sha,save_tensor
from cells import project_dual
from certificate import photo_witness,requested_costs


FULL=("baseline","certificate","support_only","certificate_top8","one_boundary","photo_gap")
PILOT=("always_photo","top1_match","angle_null")


def readout_for_wrong_noun(q,noun,permuted):
    rho=(q*noun).sum(1,keepdim=True).clamp(-1,1)
    v=permuted-(permuted*q).sum(1,keepdim=True)*q
    return rho*q+(1-rho.square()).clamp_min(0).sqrt()*normalize(v)


@torch.inference_mode()
def run(split,base,native,singletons):
    start=time.monotonic()
    sketch,photos,y,gy,coverage=reference.load_split(split)
    q=reference.query(base,sketch,k=8,beta=30.)
    u=source_geometry(sketch,base)
    support=(u@base.atoms.T).topk(8).indices.cpu()
    h,radii,simple,rival=photo_witness(photos,native)
    hc=h.cpu()
    raw_r=radii.cpu().numpy()
    raw_s=simple.cpu().numpy()
    def progress(c,n):
        print("CELL",split,int(c),n,round(time.monotonic()-start,1),flush=True)
    exact,lower=requested_costs(u.cpu().numpy(),base.atoms.cpu().numpy(),hc.numpy(),raw_r,raw_s,project_dual,progress)
    finite=np.isfinite(exact)
    print("FIXED",split,int(finite.sum()),len(y),round(time.monotonic()-start,1),flush=True)
    rfile=PREVIOUS/(split+".json");old=json.loads(rfile.read_text())
    evfile=PREVIOUS/(split+"-evidence.pt")
    assert coverage==old["coverage"] and reference.protocol()==old["protocol"] and sha(evfile)==old["evidence_sha256"]
    past=torch.load(evfile,weights_only=True,map_location="cpu")
    assert past["labels"].equal(y)
    # Read-only audit of all readily available original eight costs for which exact computation was needed.
    geom=PREVIOUS/(split+"-geometry.pt")
    assert sha(geom)==old["source_sha256"]
    oldcost=torch.load(geom,weights_only=True,map_location="cpu")
    assert support.equal(oldcost["support"])
    take=exact[np.arange(len(u))[:,None],support.numpy()]
    good=np.isfinite(take)
    reference_error=float(np.max(np.abs(take[good]-oldcost["exact"].numpy()[good]))) if good.any() else 0.
    assert reference_error<1e-8
    rr=radii.to("cuda")
    fallback_score=cosine_similarity(singletons[h],photos)
    order=np.random.default_rng(5901).permutation(601)
    derangement=np.empty_like(order)
    derangement[order]=np.roll(order,1)
    perm=torch.from_numpy(derangement).to(h.device)
    assert (perm!=torch.arange(601,device=h.device)).all()
    metrics=prior.score_metrics()
    n=len(y);ap={k:torch.zeros(n) for k in FULL};pr={k:torch.zeros(n) for k in FULL}
    pilot=past["pilot"];pids=set(pilot.tolist())
    pa={k:torch.full((n,),torch.nan) for k in PILOT};pp={k:torch.full((n,),torch.nan) for k in PILOT}
    direct=torch.zeros((n,2));count=torch.zeros((n,10),dtype=torch.int64)
    examples={};special=set(np.linspace(0,n-1,24,dtype=int));cols=torch.from_numpy(np.linspace(0,len(photos)-1,61,dtype=np.int64))
    for left in range(0,n,32):
        stop=min(n,left+32)
        rows={k:[] for k in FULL};sub={k:[] for k in PILOT};sub_y=[]
        for i in range(left,stop):
            native_q=cosine_similarity(q[i:i+1],photos)
            source=torch.from_numpy(exact[i]).to(h.device)[h]
            one=torch.from_numpy(lower[i]).to(h.device)[h]
            allowed=torch.zeros(601,dtype=torch.bool,device=h.device)
            allowed[support[i]]=True
            intop=allowed[h]
            certified=source+1e-10<rr
            flags=dict(certificate=certified,support_only=intop,certificate_top8=certified&intop,
                       one_boundary=one+1e-10<rr,photo_gap=source+1e-10<simple)
            scores={"baseline":native_q,**{k:torch.where(m,fallback_score,native_q) for k,m in flags.items()}}
            for k in FULL:rows[k].append(scores[k].cpu())
            # Labels only enter the diagnostics and official evaluator after the pair score is fixed.
            relevant=(gy==y[i]).to(h.device)
            positive=int(relevant.sum());inside=certified&intop;outside=certified&~intop
            named=(h==past["head"][i])
            count[i]=torch.tensor([positive,int((certified&relevant).sum()),int((certified&~relevant).sum()),
                int((outside&relevant).sum()),int((outside&~relevant).sum()),int((inside&relevant).sum()),
                int((intop&relevant).sum()),int((intop&~relevant).sum()),int((named&certified&relevant).sum()),
                int((flags["one_boundary"]!=certified).sum())])
            if i in pids:
                sub_y.append(i)
                angular=readout_for_wrong_noun(q[i:i+1].double(),singletons.double(),singletons[perm].double()).float()
                aux=dict(always_photo=fallback_score,top1_match=torch.where(h==support[i,0],fallback_score,native_q),
                         angle_null=torch.where(certified,cosine_similarity(angular[h],photos),native_q))
                for k in PILOT:sub[k].append(aux[k].cpu())
            if i in special:
                # Include positive decisions as well as random, negative and near-threshold pairs.
                extra=[]
                for m in (certified&relevant,certified&~relevant,outside,~certified&intop,relevant&~certified):
                    j=m.nonzero().flatten()
                    if len(j):extra.extend(j[:2].cpu().tolist())
                near=(source-rr).abs()
                extra.extend(near.topk(min(4,len(near)),largest=False).indices.cpu().tolist())
                col=torch.unique(torch.cat((cols,torch.tensor(extra,dtype=torch.int64))))
                examples[i]=dict(photos=col,word=hc[col],radius=radii[col].cpu(),accept=certified[col].cpu(),
                                 scores={k:v[col].cpu() for k,v in scores.items()})
            direct[i]=torch.tensor(prior.official_rank_check(rows["certificate"][-1],y[i],gy,split))
        for k in FULL:
            a,b,mk,pk=metrics(rows[k],photos,y[left:stop],gy,split)
            ap[k][left:stop]=a;pr[k][left:stop]=b
        assert direct[left:stop,0].equal(ap["certificate"][left:stop]) and direct[left:stop,1].equal(pr["certificate"][left:stop])
        if sub_y:
            for k in PILOT:
                a,b,_,_=metrics(sub[k],photos,y[sub_y],gy,split)
                pa[k][sub_y]=a;pp[k][sub_y]=b
        if left%1728==0:print("RANK",split,stop,n,round(time.monotonic()-start,1),flush=True)
    assert past["ap"]["baseline"].equal(ap["baseline"]) and past["precision"]["baseline"].equal(pr["baseline"])
    exact_name=past["head"]
    retained=(support==exact_name[:,None]).any(1)
    cohort=torch.where(retained,0,torch.where(exact_name>=0,1,2))
    summary={}
    for k in FULL:
        delta=ap[k].double()-ap["baseline"].double()
        summary[k]=dict(mAP=float(ap[k].mean()),precision=float(pr[k].mean()),delta=float(delta.mean()),
                        class_CI95=prior.summarize(delta,y)["cluster_CI95"],
                        cohorts={n:dict(count=int((cohort==j).sum()),delta=float(delta[cohort==j].mean()) if (cohort==j).any() else None)
                                for j,n in enumerate(("name_in_top8","name_outside_top8","name_absent"))})
    comparisons={k:prior.summarize(ap["certificate"].double()-ap[k].double(),y) for k in FULL if k!="certificate"}
    evidence=HERE/(split+"-evidence.pt")
    save_tensor(dict(labels=y,head=exact_name,support=support,cohort=cohort,ap=ap,precision=pr,official=direct,count=count,
           pilot=pilot,pilot_ap={k:v[pilot] for k,v in pa.items()},pilot_pr={k:v[pilot] for k,v in pp.items()},examples=examples,
           photo_word=hc,photo_radius=radii.cpu(),photo_nearest_boundary=rival.cpu()),evidence)
    pos=int(count[:,0].sum());neg=n*len(photos)-pos
    proportions=dict(accepted_positive=float(count[:,1].sum())/pos,accepted_negative=float(count[:,2].sum())/neg,
        outside_positive=float(count[:,3].sum())/pos,outside_negative=float(count[:,4].sum())/neg,
        support_positive=float(count[:,6].sum())/pos,support_negative=float(count[:,7].sum())/neg,
        correct_noun_accept_positive=float(count[:,8].sum())/pos,change_vs_one_boundary=float(count[:,9].sum())/(pos+neg))
    result=dict(split=split,queries=n,gallery=len(photos),coverage=coverage,protocol=old["protocol"],map_k=mk,p_k=pk,
                full_benchmark=True,inductive=True,unseen_previously_inspected=True,training=False,gradients=False,
                primary="certificate",score="direct cosine between a single selected text and one original RGB",
                full=summary,comparisons=comparisons,selection=proportions,official_rank_equivalent_every_query=True,
                evaluated_source_cells=int(finite.sum()),overlapping_frozen_top8_cells=int(good.sum()),previous_source_max_error=reference_error,
                pilot={**{k:float(ap[k][pilot].mean()) for k in FULL},**{k:float(pa[k][pilot].mean()) for k in PILOT}},
                evidence_sha256=sha(evidence),seconds=time.monotonic()-start)
    f=HERE/(split+".json");tmp=f.with_suffix(".partial");tmp.write_text(json.dumps(result,indent=2,allow_nan=False));tmp.replace(f)
    print("COMPLETE",split,{k:round(v["mAP"],6) for k,v in summary.items()},flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("splits",nargs="+",choices=prior.SPLITS)
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    base,native,projected,_=prior.assets()
    singletons=normalize(projected,dim=-1).float()
    for split in parser.parse_args().splits:
        assert not (HERE/(split+".json")).exists()
        run(split,base,native,singletons)
