"""Test ordinal, gallery-defined questions on the difficult fixed semantic retrieval boundaries."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from gain_budget import all_paths, sha
from gallery_question_transfer import vote
from geometry import neighbors, p, read
from prompt_switch_test import same_article_text

NAMES = ("absolute", "percentile", "two_words_one_prompt", "two_words_both_prompts",
         "matched_other_reference", "foreign_sketch", "heldout_robust")


def single_threshold(values, names, weights, query):
    # Only complete groups can be separated by one threshold, even when many ranks are tied.
    flat = values.flatten(1,2).transpose(1,2)
    ordered, order = flat.sort(dim=2,stable=True)
    signed_weights = weights.clone()
    signed_weights[:,1] *= -1
    weights_sorted = signed_weights.flatten(1)[:,None].expand_as(flat).gather(2,order)
    gaps = weights_sorted.cumsum(2)[:,:,:-1]
    valid = ordered[:,:,1:] > ordered[:,:,:-1]
    score = (gaps.abs()*1e10).round().masked_fill(~valid,-1)
    pos = score.flatten(1).argmax(1)
    width = gaps.shape[2]
    word_idx, cut_idx = pos//width,pos%width
    rows = torch.arange(len(pos),device="cuda")
    cutoff = .5*(ordered[rows,word_idx,cut_idx].double()+ordered[rows,word_idx,cut_idx+1].double())
    orient = -gaps[rows,word_idx,cut_idx].sign()
    return vote(query[rows,names[rows,word_idx]],cutoff,orient)


def candidate_response(logits, ix, names, refs):
    rows = torch.arange(len(ix),device="cuda")[:,None,None]
    all_scores = logits[ix]
    first = all_scores.gather(3,names[:,None,None,:].expand(-1,2,ix.shape[2],-1))
    second = all_scores[:,:,:,None,refs[0]:refs[1]]
    anchor_ids = torch.arange(refs[0],refs[1],device="cuda")
    return ((first[...,None]>second) | ((first[...,None]==second) & (names[:,None,None,:,None]<anchor_ids))).float()


def select_two(gap_d, gap_p, robust, names):
    if robust:
        pos = torch.minimum(gap_d,gap_p)
        neg = torch.minimum(-gap_d,-gap_p)
        orient = torch.where(pos>neg,1.,torch.where(neg>pos,-1.,gap_p.sign()))
        obj = torch.maximum(pos,neg)
    else:
        orient, obj = gap_p.sign(),gap_p.abs()
    # Ties have no privileged candidate side. Row order breaks equal-scoring word pairs.
    ref_ids = torch.arange(obj.shape[-1],device="cuda")
    obj = (obj*1e6).round().masked_fill(names[:,:,None]==ref_ids,-torch.inf)
    key = obj.flatten(1).argmax(1)
    w,r = key//obj.shape[-1],key%obj.shape[-1]
    batch = torch.arange(len(key),device="cuda")
    return w,r,orient[batch,w,r]


def observe(logits, w, r, orient):
    a,b = logits.gather(1,w[:,None]).flatten(),logits.gather(1,r[:,None]).flatten()
    bit = (a>b) | ((a==b)&(w<r))
    return .5 + .5*orient*(2*bit.double()-1)


def held_photo_answer(logits, ix, mask, w, r, orient):
    a = logits[ix,w[:,None,None]]
    b = logits[ix,r[:,None,None]]
    bit = (a>b) | ((a==b) & (w<r)[:,None,None])
    answer = .5+.5*orient[:,None,None]*(2*bit.double()-1)
    answer[:,1] = 1-answer[:,1]
    return ((answer*mask).sum(2)/mask.sum(2)).mean(1)


def aggregate(rows, allowed):
    arr = np.full((len(allowed),2,len(NAMES)),np.nan)
    for i,c in enumerate(allowed):
        for order in (0,1):
            group = rows[(rows[:,1]==c)&(rows[:,2]==order)]
            if len(group):
                ids,inv,n = np.unique(group[:,0],return_inverse=True,return_counts=True)
                arr[i,order] = (group[:,3:]/n[inv,None]).sum(0)/len(ids)
    def mean(z,ax):
        n = np.isfinite(z).sum(ax)
        assert (n>0).all()
        return np.nansum(z,ax)/n
    sample = np.random.default_rng(42).integers(len(allowed),size=(10000,len(allowed)))
    central = mean(arr,0).mean(0)
    boot = mean(arr[sample],1).mean(1)
    compare = (0,1,2,4,5)
    def delta(x):
        return np.concatenate((x,x[...,3,None]-x[...,list(compare)]),axis=-1)
    point = delta(central)
    lo,hi = np.quantile(delta(boot),[.025,.975],axis=0)
    keys = list(NAMES)+["versus_"+NAMES[j] for j in compare]
    return {k:[float(point[i]),float(lo[i]),float(hi[i])] for i,k in enumerate(keys)}


@torch.inference_mode()
def main(split, part):
    torch.manual_seed(42)
    torch.set_num_threads(1)
    splits = json.loads((p/"classes.json").read_bytes())
    cls = splits[split]
    data = torch.load(p/f"gain-budget-{split}.pt",weights_only=True)
    gi,qi=data["gallery_ids"].tolist(),data["query_ids"].tolist()
    own,truth,labels=[data[k].cuda() for k in ("source_ids_in_gallery","query_labels","gallery_labels")]
    yn,v,_=read("photo")
    sn,x,_=read("sketch")
    if [yn[i] for i in gi]!=[cls[j] for j in labels.tolist()] or [sn[i] for i in qi]!=[cls[j] for j in truth.tolist()]:
        raise ValueError("Image order changed")
    v,x=v[gi],x[qi]
    pt=torch.load(p/"photo.pt",weights_only=True).cuda()
    st=torch.load(p/"drawing.pt",weights_only=True).cuda()
    clip=torch.jit.load("/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt",map_location="cuda").eval()
    ref=same_article_text(clip,st,pt)
    tau=float(clip.logit_scale.exp())
    del clip
    pd,pp,sd=v@st.T,v@ref.T,x@st.T
    rank_p=pp.argsort(dim=1,stable=True).argsort(dim=1).float()
    rank_s=sd.argsort(dim=1,stable=True).argsort(dim=1).float()
    probs=((tau*pd).softmax(1)+(tau*pp).softmax(1))/2
    k=pp.shape[1]
    cached=np.load(p/f"prompt-switch-{split}.npz")
    table=torch.as_tensor(np.array_split(cached["fixed_pairs"],2)[part],device="cuda")
    nn=neighbors(v)
    import hashlib
    ps=all_paths("photo")
    fold=torch.tensor([hashlib.sha256(("42/"+Path(ps[i]).parent.name+"/"+Path(ps[i]).stem).encode()).digest()[0]%2
                       for i in gi],device="cuda")
    # Average other sketches by object first, then by class.
    subject_count=own.bincount(minlength=len(v))[own].double()
    wc=(truth[None]==torch.arange(len(cls),device="cuda")[:,None]).double()/subject_count[None]
    wc/=wc.sum(1,keepdim=True)
    all_scores, all_ids=[],[]
    for tab in table.split(20):
        qid,pos,neg,_,_=tab.T
        ix=nn[torch.stack((pos,neg),1)]
        valid=(ix!=pos[:,None,None])&(ix!=neg[:,None,None])&(ix!=own[qid,None,None])
        chunk_scores,chunk_ids=[],[]
        rr=torch.arange(len(tab),device="cuda")
        for side in (0,1):
            mask=valid&(fold[ix]==side)
            other=valid&(fold[ix]!=side)
            if min(mask.sum(2).min().item(),other.sum(2).min().item())<4:
                raise ValueError("Insufficient donor count")
            weight=mask.double()/mask.sum(2,keepdim=True)
            pooled=(weight[...,None]*probs[ix]).sum(2).mean(1)
            names=pooled.argsort(dim=1,descending=True,stable=True)[:,:8].sort(dim=1).values
            cols=names[:,None,None,:].expand(-1,2,ix.shape[2],-1)
            absolute=single_threshold(pp[ix].gather(3,cols),names,weight,sd[qid])
            percentile=single_threshold(rank_p[ix].gather(3,cols),names,weight,rank_s[qid])
            freq=[]
            for bank in (pd,pp):
                parts=[]
                for start in range(0,k,96):
                    bits=candidate_response(bank,ix,names,(start,min(start+96,k)))
                    parts.append((weight[:,:,:,None,None].float()*bits).sum(2))
                freq.append(torch.cat(parts,3))
            gap_d,gap_p=[f[:,0]-f[:,1] for f in freq]
            wo,ro,go=select_two(gap_d,gap_p,False,names)
            wj,rj,gj=select_two(gap_d,gap_p,True,names)
            wo,wj_name=names[rr,wo],names[rr,wj]
            given=observe(sd[qid],wj_name,rj,gj)
            only_photo=observe(sd[qid],wo,ro,go)
            base_rate=.5*(freq[0].mean(1)+freq[1].mean(1))
            hz=base_rate[rr,wj,:]
            distance=(hz-hz[rr,rj,None]).abs()
            distance[rr,rj]=torch.inf
            distance[rr,wj_name]=torch.inf
            alt=distance.argmin(1)
            replaced=observe(sd[qid],wj_name,alt,gj)
            a,b=sd[:,wj_name],sd[:,rj]
            bit=(a>b)|((a==b)&(wj_name<rj)[None])
            rates=wc @ bit.double()
            prob=(rates.sum(0)-rates[truth[qid],rr]-rates[labels[neg],rr])/(len(cls)-2)
            foreign=.5+.5*gj*(2*prob-1)
            accuracy=held_photo_answer(pp,ix,other,wj_name,rj,gj)
            chunk_scores.append(torch.stack((absolute,percentile,only_photo,given,replaced,foreign,accuracy),1))
            chunk_ids.append(torch.stack((wj_name,rj,gj,alt),1))
        all_scores.append(torch.stack(chunk_scores,1))
        all_ids.append(torch.stack(chunk_ids,1))
    measures=torch.cat(all_scores)
    qid,_,_,order,_=table.T
    rows=torch.cat((own[qid,None],truth[qid,None],order[:,None],measures.mean(1)),1).cpu().numpy()
    shard=p/f"ordinal-questions-{split}-part{part}.npz"
    np.savez_compressed(shard,fixed_pairs=table.cpu().numpy(),questions=torch.cat(all_ids).cpu().numpy(),
                        measurements=measures.cpu().numpy(),by_source=rows)
    print(f"Saved {len(table)} fixed pairs",flush=True)


def merge(split):
    splits=json.loads((p/"classes.json").read_bytes())
    cls=splits[split]
    parts=[np.load(p/f"ordinal-questions-{split}-part{n}.npz") for n in (0,1)]
    combined={key:np.concatenate([part[key] for part in parts]) for key in parts[0].files}
    expected=np.load(p/f"prompt-switch-{split}.npz")["fixed_pairs"]
    if not np.array_equal(combined["fixed_pairs"],expected):
        raise ValueError("Shards did not reconstruct the full eligible panel")
    rows=combined["by_source"]
    measured=json.loads((p/f"gain-budget-{split}.json").read_bytes())
    shared=set(splits["sketchy_1"])&set(splits["sketchy_2"])
    all_stats=aggregate(rows,list(range(len(cls))))
    private=aggregate(rows,[i for i,c in enumerate(cls) if c not in shared])
    decision=all(all_stats["versus_"+tag][1]>0 for tag in ("absolute","percentile","foreign_sketch"))
    decision=decision and private["versus_percentile"][0]>0
    out=p/f"ordinal-questions-{split}.npz"
    np.savez_compressed(out,**combined)
    result={"split":split,"seed":42,"eligible":len(rows),"queries":measured["queries"],"gallery":measured["gallery"],"all":all_stats,
            "private":private,"predeclared_pass_on_split":bool(decision),"code_sha256":sha(Path(__file__)),
            "archive_sha256":sha(out)}
    (p/f"ordinal-questions-{split}.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps({"pass":decision,"all":all_stats}),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split",choices=("sketchy_1","sketchy_2"))
    parser.add_argument("mode",choices=("0","1","merge"))
    args=parser.parse_args()
    if args.mode=="merge":
        merge(args.split)
    else:
        main(args.split,int(args.mode))
