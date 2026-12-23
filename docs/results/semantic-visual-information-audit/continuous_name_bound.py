"""Certified bounds on full-gallery AP under one continuous redistribution of two public-word probabilities."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from gain_budget import replay, sha
from geometry import p, read


def ap_from(scores, hits):
    ids=scores.argsort(dim=1,descending=True,stable=True)
    relevance=hits.gather(1,ids)
    pos=torch.arange(1,1+scores.shape[1],dtype=torch.float64,device=scores.device)
    metric=(relevance*relevance.cumsum(1)/pos).sum(1)/relevance.sum(1)
    return metric,ids


def optimistic(u,v,hits):
    highest=torch.maximum(u,v)
    lowest=torch.minimum(u,v)
    # Give hits priority at tied bounds. The additional floating-point envelope covers evaluation
    # of a convex combination of FP64 endpoints in [0,1], including fused and unfused operations.
    upper=torch.where(hits,highest+4e-15,lowest-4e-15)
    return ap_from(upper,hits)[0]


def optimize(start,end,hits,base_t,max_depth):
    direction=end-start
    def actual(trow):
        return ap_from(start+trow[:,None]*direction,hits)[0]
    n=len(start)
    optimum=actual(base_t)
    best_t=base_t.clone()
    for t in (0.,1.):
        loc=torch.full_like(base_t,t)
        candidate=actual(loc)
        new=candidate>optimum
        best_t[new]=t
        optimum=torch.maximum(optimum,candidate)
    upper=optimistic(start,end,hits)
    if (upper+1e-12<optimum).any():raise ValueError("Initial upper bound is invalid")
    stack=[(0.,1.,torch.arange(n,device=start.device),upper,0)]
    remaining=optimum.clone()
    cells=torch.zeros(n,device=start.device,dtype=torch.int64)
    eps=1e-9
    while stack:
        left,right,rows,ub,depth=stack.pop()
        # Store each discarded bound. Even tolerance-based pruning cannot understate the final upper bound.
        mask=ub>optimum[rows]+eps
        if (~mask).any():
            ix=rows[~mask]
            remaining[ix]=torch.maximum(remaining[ix],ub[~mask])
        rows,ub=rows[mask],ub[mask]
        if not len(rows):
            continue
        if depth==max_depth:
            remaining[rows]=torch.maximum(remaining[rows],ub)
            continue
        cells[rows]+=1
        lo=start[rows]+left*direction[rows]
        hi=start[rows]+right*direction[rows]
        mid_t=(left+right)/2
        middle=start[rows]+mid_t*direction[rows]
        rel=hits[rows]
        value=ap_from(middle,rel)[0]
        if (value>ub+1e-10).any():raise ValueError("An achievable point exceeds its interval upper")
        improve=value>optimum[rows]
        optimum[rows]=torch.maximum(optimum[rows],value)
        best_t[rows[improve]]=mid_t
        uleft=optimistic(lo,middle,rel)
        uright=optimistic(middle,hi,rel)
        stack.extend(((left,mid_t,rows,torch.minimum(ub,uleft),depth+1),
                      (mid_t,right,rows,torch.minimum(ub,uright),depth+1)))
    return best_t,optimum,torch.maximum(remaining,optimum),cells


def verify_bound():
    # In a small gallery every interval has finitely many rank orders. Enumerate all pair crossings.
    rng=np.random.default_rng(42)
    worst_width=0.
    tested=0
    for _ in range(24):
        n=12
        z=rng.uniform(size=(2,n))
        obs=np.array([True,False,False]*4)
        rng.shuffle(obs)
        first=torch.as_tensor(z[0:1],device="cuda")
        last=torch.as_tensor(z[1:2],device="cuda")
        rel=torch.as_tensor(obs[None],device="cuda")
        _,low,high,_=optimize(first,last,rel,torch.tensor([.37],device="cuda",dtype=torch.float64),5)
        m=z[1]-z[0]
        roots=[0.,1.]
        for i in range(n):
            for j in range(i):
                t=(z[0,j]-z[0,i])/(m[i]-m[j])
                if 0<t<1:roots.append(t)
        roots=sorted(roots)
        grid=torch.as_tensor(sorted(set(roots+[(i+j)/2 for i,j in zip(roots,roots[1:])])),device="cuda",dtype=torch.float64)
        vals=ap_from(first+grid[:,None]*(last-first),rel.expand(len(grid),-1))[0]
        exact=vals.max().item()
        if not float(low)-1e-11<=exact<=float(high)+1e-11:
            raise ValueError("Interval test failed against exhaustive rank changes")
        tested+=1
        worst_width=max(worst_width,float(high-low))
    return tested,worst_width


@torch.inference_mode()
def measure(shard,depth):
    torch.set_num_threads(1)
    torch.manual_seed(42)
    checks=verify_bound()
    s="sketchy_1"
    names=json.loads((p/"classes.json").read_bytes())[s]
    archive=torch.load(p/f"gain-budget-{s}.pt",weights_only=True)
    qi,gi=archive["query_ids"].tolist(),archive["gallery_ids"].tolist()
    qt,gt=archive["query_labels"],archive["gallery_labels"]
    gn,v,_=read("photo")
    sn,x,fl=read("sketch")
    if [gn[i] for i in gi]!=[names[j] for j in gt] or [sn[i] for i in qi]!=[names[j] for j in qt]:
        raise ValueError("Invalid split ordering")
    st,pt=[torch.load(p/f"{k}.pt",weights_only=True).cuda() for k in ("drawing","photo")]
    model=torch.jit.load("/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt",map_location="cuda").eval()
    tau=float(model.logit_scale.exp())
    del model
    q=((tau*(x[qi]@st.T)).softmax(1)+(tau*(fl[qi]@st.T)).softmax(1))/2
    bank=(tau*(v[gi]@pt.T)).softmax(1).T.contiguous().double()
    rank=torch.linspace(.75,-.75,len(gi))
    feats=torch.stack((rank,(1-rank.square()).sqrt()),1)
    vec=torch.tensor([[1.,0.]])
    subset=np.array_split(np.arange(len(q)),4)[shard]
    lower,upper,actual,tstar,calls=[],[],[],[],[]
    for j in range(0,len(subset),96):
        ids=subset[j:j+96]
        qq=q[ids].double()
        words=qq.argsort(dim=1,descending=True,stable=True)[:,:2]
        pair=qq.gather(1,words)
        rest=qq.scatter(1,words,0.)@bank
        mass=pair.sum(1)
        first=rest+mass[:,None]*bank[words[:,1]]
        last=rest+mass[:,None]*bank[words[:,0]]
        t=pair[:,0]/mass
        truth=qt[ids].cuda()[:,None]==gt.cuda()[None,:]
        best,lo,hi,ncells=optimize(first,last,truth,t,depth)
        _,order=ap_from(first+best[:,None]*(last-first),truth)
        kd=replay(order,qt[ids],gt,s,vec,feats)
        if not np.allclose(kd[:,0].numpy(),lo.cpu().numpy(),rtol=0,atol=3e-7):
            raise ValueError("Achievable AP does not agree with KD")
        lower.append(lo.cpu().numpy());upper.append(hi.cpu().numpy());tstar.append(best.cpu().numpy())
        calls.append(ncells.cpu().numpy());actual.append(kd.numpy())
    out=p/f"continuous-names-{s}-d{depth}-part{shard}.npz"
    np.savez_compressed(out,query_ids=subset,lower=np.concatenate(lower),upper=np.concatenate(upper),
                        kd=np.concatenate(actual),fraction=np.concatenate(tstar),visited=np.concatenate(calls),
                        toy_checks=np.array(checks))
    print(json.dumps({"rows":len(subset),"bounds":[np.concatenate(lower).mean()*100,np.concatenate(upper).mean()*100]}),flush=True)


def merge(depth):
    s="sketchy_1"
    files=[np.load(p/f"continuous-names-{s}-d{depth}-part{i}.npz") for i in range(4)]
    state={k:np.concatenate([r[k] for r in files]) for k in ("query_ids","lower","upper","kd","fraction","visited")}
    ref=json.loads((p/f"gain-budget-{s}.json").read_bytes())
    if not np.array_equal(state["query_ids"],np.arange(ref["queries"])):raise ValueError("Incomplete split")
    if (state["lower"]>state["upper"]+1e-11).any():raise ValueError("Invalid bounds")
    values=[100*state["lower"].mean(),100*state["upper"].mean()]
    archive=p/f"continuous-names-{s}-d{depth}.npz"
    np.savez_compressed(archive,**state)
    result={"split":s,"seed":42,"depth":depth,"queries":ref["queries"],"gallery":ref["gallery"],
            "map_lower_upper":values,"gain_lower_upper":[z-ref["global_KD_percents"]["semantic"][0] for z in values],
            "achieved_mAP_and_precision":(100*state["kd"].mean(0)).tolist(),"mean_cells_refined":float(state["visited"].mean()),
            "toy_checks":int(files[0]["toy_checks"][0]),"code_sha256":sha(Path(__file__)),
            "kd_sha256":sha(p/"kd_eval.py"),"archive_sha256":sha(archive)}
    (p/f"continuous-names-{s}-d{depth}.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part",choices=("0","1","2","3","merge"))
    parser.add_argument("--depth",type=int,default=3)
    args=parser.parse_args()
    if args.part=="merge":merge(args.depth)
    else:measure(int(args.part),args.depth)
