"""Select a single text interpretation using the geometry of the frozen sketch classifier."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn.functional import normalize,cosine_similarity

from cells import cell_costs

HERE=Path(__file__).resolve().parent
ROOT=Path("/kaggle/working/clip-rank")
PREV=ROOT/"counterfactual-text-contrast-v1"
sys.path.insert(0,str(PREV))
spec=importlib.util.spec_from_file_location("archived_counterfactual_scoring",PREV/"run.py")
prior=importlib.util.module_from_spec(spec)
spec.loader.exec_module(prior)
reference,source_geometry=prior.reference,prior.source_geometry
sha,save_tensor=prior.sha,prior.save_tensor
FULL=("baseline","selected_text","free_choice","one_boundary","raw_gap","charged")


def target_readings(scores, costs):
    """Option zero keeps the unresolved query. All other options return one actual noun text."""
    angles=scores.double().clamp(-1,1).acos()
    out={"baseline":scores[0]}
    choices={}
    for name,fee in costs.items():
        loss=angles+fee[:,None]
        best=loss.argmin(0,keepdim=True)
        out[name]=scores.gather(0,best).squeeze(0)
        choices[name]=best.squeeze(0)
        if name=="selected_text":
            out["charged"]=loss.gather(0,best).squeeze(0).cos().float()
    return out,choices


@torch.inference_mode()
def run(split,base):
    start=time.monotonic()
    sketch,gallery,y,gy,coverage=reference.load_split(split)
    original=reference.query(base,sketch,k=8,beta=30.)
    u=source_geometry(sketch,base)
    vals,ids=(u@base.atoms.T).topk(8)
    support=ids.cpu()
    costs,cert=cell_costs(u.cpu().numpy(),base.atoms.cpu().numpy(),support.numpy())
    costs={k:torch.from_numpy(v) for k,v in costs.items()}
    file=HERE/(split+"-geometry.pt")
    save_tensor(dict(support=support,**costs),file)
    print("COSTS",split,cert,round(time.monotonic()-start,1),flush=True)
    report=json.loads((PREV/(split+".json")).read_text())
    prev=PREV/(split+"-evidence.pt")
    assert sha(prev)==report["evidence_sha256"] and coverage==report["coverage"] and reference.protocol()==report["protocol"]
    previous=torch.load(prev,map_location="cpu",weights_only=True)
    assert y.equal(previous["labels"]) and support.equal(previous["support"])
    target=normalize(((base.target@base.output_basis)*base.output_scale)@base.output_basis.T,dim=-1).float()
    # Original KD cosine, precomputed per noun and single gallery photo, independent of any other photo.
    singleton=torch.stack([cosine_similarity(t[None],gallery) for t in target])
    metrics=prior.score_metrics()
    n=len(y)
    ap={k:torch.zeros(n) for k in FULL}
    precision={k:torch.zeros(n) for k in FULL}
    pilots=previous["pilot"]
    pset=set(pilots.tolist())
    p_ap=torch.full((n,),torch.nan)
    p_pr=torch.full_like(p_ap,torch.nan)
    masses=torch.zeros((n,7),dtype=torch.int64)
    direct=torch.zeros((n,2))
    example_rows=set(np.linspace(0,n-1,17,dtype=int))
    example_g=torch.from_numpy(np.linspace(0,len(gallery)-1,67,dtype=np.int64))
    examples={}
    offset=torch.zeros(1,dtype=torch.float64)
    device=u.device
    for left in range(0,n,32):
        stop=min(left+32,n)
        batch={k:[] for k in FULL}
        shuffle_scores=[]
        selected=[]
        for i in range(left,stop):
            s=torch.cat((cosine_similarity(original[i:i+1],gallery)[None],singleton[ids[i]]))
            vector=lambda x:torch.cat((offset,x)).to(device)
            fees=dict(selected_text=vector(costs["exact"][i]),free_choice=torch.zeros(9,dtype=torch.float64,device=device),
                      one_boundary=vector(costs["one_boundary"][i]),raw_gap=vector(costs["raw_gap"][i]))
            if i in pset:
                same=costs["exact"][i].clone()
                same[1:]=same[1:].flip(0)
                fees["permuted"]=vector(same)
            out,choices=target_readings(s,fees)
            for k in FULL:batch[k].append(out[k].cpu())
            if i in pset:
                selected.append(i)
                shuffle_scores.append(out["permuted"].cpu())
            best=choices["selected_text"].cpu()
            positive=gy==y[i]
            count=int(positive.sum())
            selected_ids=support[i][(best-1).clamp_min(0)]
            correct=(best>0)&(selected_ids==previous["head"][i])
            masses[i]=torch.tensor([int((best[positive]>0).sum()),int((best[~positive]>0).sum()),
                int(correct[positive].sum()),int((best!=choices["free_choice"].cpu()).sum()),
                int((best!=choices["one_boundary"].cpu()).sum()),count,int((best!=choices["raw_gap"].cpu()).sum())])
            if i in example_rows:
                examples[i]=dict(photos=example_g,choice=best[example_g],scores=s[:,example_g].cpu(),
                                 primary=out["selected_text"][example_g].cpu(),charged=out["charged"][example_g].cpu())
            direct[i]=torch.tensor(prior.official_rank_check(batch["selected_text"][-1],y[i],gy,split))
        for k in FULL:
            a,b,mk,pk=metrics(batch[k],gallery,y[left:stop],gy,split)
            ap[k][left:stop]=a;precision[k][left:stop]=b
        assert direct[left:stop,0].equal(ap["selected_text"][left:stop]) and direct[left:stop,1].equal(precision["selected_text"][left:stop])
        if selected:
            a,b,_,_=metrics(shuffle_scores,gallery,y[selected],gy,split)
            p_ap[selected]=a;p_pr[selected]=b
        if left%1728==0:print("RANK",split,stop,n,round(time.monotonic()-start,1),flush=True)
    assert previous["ap"]["baseline"].equal(ap["baseline"]) and previous["precision"]["baseline"].equal(precision["baseline"])
    retained=(support==previous["head"][:,None]).any(1)
    full={}
    for name in FULL:
        delta=ap[name].double()-ap["baseline"].double()
        full[name]=dict(mAP=float(ap[name].mean()),precision=float(precision[name].mean()),delta=float(delta.mean()),
                        interval=prior.summarize(delta,y)["cluster_CI95"],exact_name_in_support=int(retained.sum()),
                        delta_on_retained=float(delta[retained].mean()),delta_on_others=float(delta[~retained].mean()))
    primary=ap["selected_text"].double()
    compare={k:prior.summarize(primary-ap[k].double(),y) for k in ("free_choice","one_boundary","raw_gap")}
    outfile=HERE/(split+"-evidence.pt")
    save_tensor(dict(labels=y,head=previous["head"],ap=ap,precision=precision,masses=masses,official=direct,
                     pilot=pilots,permuted_AP=p_ap[pilots],permuted_P=p_pr[pilots],examples=examples),outfile)
    amount=n*len(gallery)
    result=dict(split=split,queries=n,gallery=len(gallery),map_k=mk,p_k=pk,coverage=coverage,protocol=report["protocol"],
        primary="selected_text",full_benchmark=True,inductive=True,unseen_previously_inspected=True,training=False,
        score="direct CLIP cosine between one selected text and the individual original RGB",
        full=full,vs_controls=compare,pilot={**{k:float(ap[k][pilots].mean()) for k in FULL},"permuted":float(p_ap[pilots].mean())},
        fees=dict(certificates=cert,mean_angular_cost=costs["exact"].mean(0).tolist(),
                  less_tight_single_boundary_slots=int((costs["exact"]-costs["one_boundary"]>1e-8).sum())),
        selection=dict(active_singleton_on_relevant=float(masses[:,0].double().sum()/masses[:,5].sum()),
                       active_singleton_on_irrelevant=float(masses[:,1].double().sum()/(amount-masses[:,5].sum())),
                       correct_singleton_on_relevant=float(masses[:,2].double().sum()/masses[:,5].sum()),
                       changed_vs_free=float(masses[:,3].double().sum()/amount),
                       changed_vs_one_boundary=float(masses[:,4].double().sum()/amount),changed_vs_gap=float(masses[:,6].double().sum()/amount)),
        source_sha256=sha(file),evidence_sha256=sha(outfile),official_rank_equivalent_all_queries=True,seconds=time.monotonic()-start)
    dest=HERE/(split+".json");tmp=dest.with_suffix(".partial")
    tmp.write_text(json.dumps(result,indent=2,allow_nan=False));tmp.replace(dest)
    print("COMPLETE",split,{k:round(v["mAP"],6) for k,v in full.items()},flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("splits",nargs="+",choices=prior.SPLITS)
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    base=prior.load_base("cuda")
    for s in parser.parse_args().splits:
        assert not (HERE/(s+".json")).exists()
        run(s,base)
