"""Oracle mAP bounds for local rank changes. This diagnostic uses class labels after baseline retrieval."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import torch

from gain_budget import sha
from geometry import p, read
from kd_eval import _retrieval_metrics


def prefix_envelopes(prefix, t, d):
    last = prefix.shape[1]-1
    left, right = (t-d).clamp(min=0), (t+d).clamp(max=last)
    upper = torch.minimum(prefix[:,right], t-left+prefix[:,left])
    lower = torch.maximum(prefix[:,left], t-right+prefix[:,right])
    return upper, lower


def metric(hits, pk):
    count=hits.cumsum(dim=1)
    position=torch.arange(1,1+hits.shape[1],device=hits.device,dtype=torch.float64)
    ap=(hits*count/position).sum(1)/count[:,-1].clamp_min(1)
    return torch.stack((ap,count[:,pk-1].double()/pk),1)


def optimum(prefix, d, cutoff, pk, preserve_precision):
    """The lexicographically earliest hits at fixed retained count maximize AP."""
    t=torch.arange(cutoff+1,device=prefix.device)
    upper,lower=prefix_envelopes(prefix,t,d)
    if cutoff==prefix.shape[1]-1:
        return upper.diff(dim=1).bool()
    # With KD's AP@K each admissible number of retained positives has its own denominator.
    # For each m the optimal prefix is min(U(t),m). Evaluate the AP at each positive rank.
    u=upper[:,1:]
    onset=upper.diff(dim=1).bool()
    sums=(u.double()*onset/t[1:]).cumsum(dim=1)
    limit=lower[:,-1] if not preserve_precision else torch.maximum(lower[:,-1],prefix[:,cutoff])
    feasible=onset & (u>=limit[:,None])
    choices=(sums/u.clamp_min(1)).masked_fill(~feasible,-torch.inf)
    best=choices.amax(1,keepdim=True)
    # Among equal AP optima retain as many positives as possible.
    picked=torch.where(feasible & (choices==best),u,0).amax(1)
    if (picked<limit).any():
        raise ValueError("No feasible retained hit count")
    return torch.minimum(upper,picked[:,None]).diff(dim=1).bool()


def exhaustive_check():
    # Enumerate all binary originals and all unique hit sequences attainable on at most seven images.
    cases=0
    for n in (5,7):
        all_seq=np.array(list(itertools.product((0,1),repeat=n)))
        for seq in all_seq:
            same=all_seq[all_seq.sum(1)==seq.sum()]
            span=np.zeros(len(same),dtype=int)
            for v in (0,1):
                original=np.flatnonzero(seq==v)
                if len(original):
                    aligned=np.stack([np.flatnonzero(row==v) for row in same])
                    span=np.maximum(span,np.abs(aligned-original).max(1))
            prefix=torch.tensor(np.r_[0,seq.cumsum()])[None,:]
            for cut in (n-2,n):
                trial=torch.tensor(same[:,:cut]).bool()
                scored=metric(trial,min(cut,3)).numpy()
                counts=same[:,:cut].sum(1)
                for bound in (0,1,2,n):
                    for keep in (True,False):
                        feasible=(span<=bound) & ((counts>=seq[:cut].sum()) if keep and cut<n else True)
                        exact=scored[feasible,0].max()
                        picked=optimum(prefix,bound,cut,min(3,cut),keep)
                        calculated=metric(picked,min(3,cut))[0,0].item()
                        if abs(exact-calculated)>1e-12:
                            raise ValueError((seq.tolist(),cut,bound,keep,exact,calculated))
                        if keep and picked.sum().item()<seq[:cut].sum():
                            raise ValueError("A protected prefix lost a relevant item")
                        cases+=1
    return cases


def kd_replay(indicators, split, vector, features):
    label=torch.tensor([1])
    rows=[]
    for hits in indicators.cpu():
        ap,pr,mk,pk=_retrieval_metrics(vector,features,label,hits.long(),split)
        if (mk,pk)!=((200,200) if split=="sketchy_2" else (0,100)):
            raise ValueError("KD cutoffs changed")
        rows.append(torch.stack((ap,pr)))
    return torch.stack(rows).double()


@torch.inference_mode()
def main(split):
    torch.manual_seed(42)
    torch.set_num_threads(1)
    check=exhaustive_check()
    archive=torch.load(p/f"gain-budget-{split}.pt",weights_only=True,map_location="cpu")
    gallery_ids, query_ids=archive["gallery_ids"].tolist(),archive["query_ids"].tolist()
    labels=archive["gallery_labels"].cuda()
    truth=archive["query_labels"].cuda()
    cls=json.loads((p/"classes.json").read_bytes())[split]
    gnames,photos,_=read("photo")
    qnames,sketches,flip=read("sketch")
    assert [gnames[i] for i in gallery_ids]==[cls[j] for j in labels.tolist()]
    assert [qnames[i] for i in query_ids]==[cls[j] for j in truth.tolist()]
    pt=torch.load(p/"photo.pt",weights_only=True).cuda()
    st=torch.load(p/"drawing.pt",weights_only=True).cuda()
    model=torch.jit.load("/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt",map_location="cuda")
    tau=float(model.logit_scale.exp())
    del model
    bank=(tau*(photos[gallery_ids]@pt.T)).softmax(1)
    q=((tau*(sketches[query_ids]@st.T)).softmax(1)+(tau*(flip[query_ids]@st.T)).softmax(1))/2
    n=len(bank); k=200 if split=="sketchy_2" else n
    pk=200 if split=="sketchy_2" else 100
    cosine=torch.linspace(.75,-.75,k)
    features=torch.stack((cosine,(1-cosine.square()).sqrt()),dim=1)
    vector=torch.tensor([[1.,0.]])
    fixed=np.load(p/f"prompt-switch-{split}.npz")["fixed_pairs"]
    fixed_ids=torch.full((len(q),2),-1,dtype=torch.long,device="cuda")
    fixed_ids[fixed[:,0]]=torch.as_tensor(fixed[:,1:3],device="cuda")
    if not ((labels[fixed_ids[fixed[:,0],0]]==truth[fixed[:,0]])&(labels[fixed_ids[fixed[:,0],1]]!=truth[fixed[:,0]])).all():
        raise ValueError("Wrong fixed-pair source table")
    prefix=torch.empty((len(q),n+1),device="cuda",dtype=torch.int32)
    prefix[:,0]=0
    audited=[]
    total_flips,source_between=0,0
    base_cpu=[]
    for start in range(0,len(q),192):
        sl=slice(start,start+192)
        s=q[sl]@bank.T.contiguous()
        first=s.topk(k,dim=1).indices
        if k<n:
            all_ids=s.argsort(dim=1,descending=True,stable=True)
            marker=torch.ones_like(all_ids,dtype=torch.bool)
            marker.scatter_(1,first,False)
            tail=all_ids[marker.gather(1,all_ids)].reshape(len(s),n-k)
            ranking=torch.cat((first,tail),1)
        else:
            ranking=first
        y=labels[ranking]==truth[sl,None]
        prefix[sl,1:]=y.cumsum(1,dtype=torch.int32)
        base_cpu.append(kd_replay(y[:,:k],split,vector,features))
        inv=torch.empty_like(ranking)
        inv.scatter_(1,ranking,torch.arange(n,device="cuda")[None].expand_as(ranking))
        ids=fixed_ids[sl]
        eligible=ids[:,0]>=0
        ix=inv.gather(1,ids.clamp_min(0))
        rr=torch.nonzero(eligible & (ix[:,0]>ix[:,1])).flatten()
        a,b=ix[rr,0],ix[rr,1]
        total_flips+=len(rr)
        if len(rr):
            # The exact source is the only excluded ID in the baseline pair selection.
            # A score tie in the original order can separate equal-valued photos as well.
            source_between+=int((a-b>1).sum())
            y[rr,a]=False
            y[rr,b]=True
        audited.append(kd_replay(y[:,:k],split,vector,features))
    baseline=torch.cat(base_cpu)
    if not torch.equal(baseline,archive["original_KD"]["semantic"].double()):
        raise ValueError("Original KD baseline differs per query")
    measured={"semantic":baseline.numpy(),"fix_the_one_measured_pair":torch.cat(audited).numpy()}
    base_map=float(100*baseline[:,0].mean())
    def bounds(radius,keep,official=False):
        rows=[]
        for pref in prefix.split(128):
            seq=optimum(pref,radius,k,pk,keep)
            exact=metric(seq,pk)
            if official:
                replayed=kd_replay(seq,split,vector,features)
                if not torch.allclose(exact.cpu(),replayed,rtol=0,atol=5e-7):
                    raise ValueError("Optimized ranks failed the original KD metric")
                rows.append(replayed)
            else:
                rows.append(exact.cpu())
        return torch.cat(rows)
    capacity={}
    def level(d,guard):
        key=f"{d}_{guard}"
        if key not in capacity:
            vals=bounds(d,guard)
            capacity[key]=(100*vals.mean(0)).tolist()
        return capacity[key][0]-base_map
    minimum={}
    targets=(4,5)
    guards=(True,False) if k<n else (True,)
    for guard in guards:
        for target in targets:
            lo,hi=0,1
            while level(hi,guard)<target:
                if hi>=n:raise ValueError("Even a perfect ordering misses the target")
                lo,hi=hi,min(2*hi,n)
            while hi>lo+1:
                mid=(hi+lo)//2
                if level(mid,guard)>=target:hi=mid
                else:lo=mid
            minimum[f"{target}_{guard}"]=hi
    if k==n:
        minimum.update({f"{t}_False":minimum[f"{t}_True"] for t in targets})
    requested={(1,g) for g in guards}
    for g in guards:
        for t in targets:
            d=minimum[f"{t}_{g}"]
            requested.update(((d-1,g),(d,g)))
    for radius,keep in sorted(requested):
        key=f"radius_{radius}_keep_{keep}"
        measured[key]=bounds(radius,keep,official=True).numpy()
        if keep and np.any(measured[key][:,1] < measured["semantic"][:,1]-2e-6):
            raise ValueError("An AP-optimal reconstruction lost protected precision")
    out=p/f"rank-movement-{split}.npz"
    np.savez_compressed(out,query_ids=archive["query_ids"].numpy(),**measured)
    table={"split":split,"seed":42,"queries":len(q),"gallery":n,"checks_enumerated":check,
           "pair_queries":len(fixed),"fixable_wrong_order":total_flips,"swaps_spanning_an_intervening_photo":source_between,
           "minimal_radius":minimum,"endpoints":{key:(100*v.mean(0)).tolist() for key,v in measured.items()},
           "code_sha256":sha(Path(__file__)),"kd_sha256":sha(p/"kd_eval.py"),"archive_sha256":sha(out)}
    (p/f"rank-movement-{split}.json").write_text(json.dumps(table,indent=2)+"\n")
    print(json.dumps(table),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split",choices=("sketchy_1","sketchy_2"))
    main(parser.parse_args().split)
