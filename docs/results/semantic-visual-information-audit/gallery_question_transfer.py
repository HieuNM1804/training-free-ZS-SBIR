"""Check transfer of gallery-discovered one-word decisions at fixed baseline pair boundaries."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from gain_budget import all_paths, sha
from geometry import neighbors, p, read


def question(values, neighborhood, mask):
    # A two-sample KS witness, allowing both threshold orientations and only complete tied groups.
    a = values[neighborhood]
    n = neighborhood.shape[-1]
    w = mask.double()/mask.sum(2,keepdim=True)
    w[:,1] *= -1
    flat = a.flatten(1,2).transpose(1,2)
    sorted_val, order = flat.sort(dim=2,stable=True,descending=False)
    weights = w.flatten(1)[:,None,:].expand_as(flat).gather(2,order)
    sums = weights.cumsum(2)
    gap = sorted_val[:,:,1:] > sorted_val[:,:,:-1]
    opportunity = sums[:,:,:-1].abs().masked_fill(~gap,-1)
    # Quantize numerically equal rational imbalance before deterministic tie breaking.
    score, where = (opportunity*1e10).round().max(2)
    col = score.argmax(1)
    row = torch.arange(len(col),device=col.device)
    j = where[row,col]
    lo,hi = sorted_val[row,col,j],sorted_val[row,col,j+1]
    boundary = (lo.double()+hi.double())/2
    sign = sums[row,col,j].sign()
    # Positive above means A, and positive cumulative below corresponds to A favoring smaller values.
    return col, boundary, -sign, (1+sums[row,col,j].abs())/2


def vote(x, boundary, orientation):
    signed = (x.double()-boundary)*orientation
    return (signed>0).double()+.5*(signed==0).double()


def summarize(rows, allowed):
    # Columns in rows are source, class, original order, and all measured vote probabilities.
    nmetric=rows.shape[1]-3
    results=np.full((len(allowed),2,nmetric),np.nan)
    for i,c in enumerate(allowed):
        for j in range(2):
            sub=rows[(rows[:,1]==c)&(rows[:,2]==j)]
            if len(sub):
                ids,inv,n=np.unique(sub[:,0],return_inverse=True,return_counts=True)
                results[i,j]=(sub[:,3:]/n[inv,None]).sum(0)/len(ids)
    def calc(x,ax):
        nn=np.isfinite(x).sum(ax)
        if (nn==0).any():
            raise ValueError("Empty order stratum")
        return np.nansum(x,axis=ax)/nn
    boot=np.random.default_rng(42).integers(len(allowed),size=(10000,len(allowed)))
    m=calc(results,0).mean(0)
    b=calc(results[boot],1).mean(1)
    def add(x):
        return np.concatenate((x,(x[...,3]-x[...,1])[...,None],(x[...,4]-x[...,1])[...,None],
                               (x[...,1]-x[...,5])[...,None]),axis=-1)
    keys=("gallery_holdout","sketch_drawing","sketch_photo","source","class_peer","foreign_sketch",
          "gallery_discovery","own_minus_sketch","peer_minus_sketch","sketch_minus_foreign")
    pct=add(m)
    lo,hi=np.quantile(add(b),[.025,.975],axis=0)
    return {name:[float(pct[j]),float(lo[j]),float(hi[j])] for j,name in enumerate(keys)}


@torch.inference_mode()
def main(split):
    torch.manual_seed(42)
    torch.set_num_threads(1)
    splits=json.loads((p/"classes.json").read_bytes())
    cls=splits[split]
    data=torch.load(p/f"gain-budget-{split}.pt",weights_only=True)
    gi,qi=data["gallery_ids"].tolist(),data["query_ids"].tolist()
    own,truth,labels=[data[k].cuda() for k in ("source_ids_in_gallery","query_labels","gallery_labels")]
    photo_names,v,_=read("photo")
    sketch_names,x,_=read("sketch")
    assert [photo_names[i] for i in gi]==[cls[j] for j in labels.tolist()]
    assert [sketch_names[i] for i in qi]==[cls[j] for j in truth.tolist()]
    pt=torch.load(p/"photo.pt",weights_only=True).cuda()
    st=torch.load(p/"drawing.pt",weights_only=True).cuda()
    v,x=v[gi],x[qi]
    lx,lf,lg=x@st.T,x@pt.T,v@pt.T
    cached=np.load(p/f"prompt-switch-{split}.npz")
    pairs=torch.as_tensor(cached["fixed_pairs"],device="cuda")
    nbr=neighbors(v)
    ps=all_paths("photo")
    fold=torch.tensor([hashlib.sha256(("42/"+Path(ps[i]).parent.name+"/"+Path(ps[i]).stem).encode()).digest()[0]%2
                       for i in gi],device="cuda")
    source_count=own.bincount(minlength=len(v))[own].double()
    subject_ids=own.unique()
    statistics=[]
    words=[]
    for ids in pairs.split(14):
        qid,pos,neg,_,_=ids.T
        ix=nbr[torch.stack((pos,neg),1)]
        valid=(ix!=pos[:,None,None])&(ix!=neg[:,None,None])&(ix!=own[qid,None,None])
        fold_scores,fold_words=[],[]
        for half in (0,1):
            train=valid&(fold[ix]==half)
            test=valid&(fold[ix]!=half)
            if min(train.sum(2).min().item(),test.sum(2).min().item())<4:
                raise ValueError("Too few held/reference photos")
            col,cut,orient,discovery=question(lg,ix,train)
            held=vote(lg[ix,col[:,None,None]],cut[:,None,None],orient[:,None,None])
            held[:,1]=1-held[:,1]
            accuracy=((held*test).sum(2)/test.sum(2)).mean(1)
            actual=vote(lx[qid,col],cut,orient)
            same_prompt=vote(lf[qid,col],cut,orient)
            source=vote(lg[own[qid],col],cut,orient)
            other=(labels[subject_ids,None]==truth[qid][None])&(subject_ids[:,None]!=own[qid][None])
            other &= (subject_ids[:,None]!=pos[None])&(subject_ids[:,None]!=neg[None])
            votes=vote(lg[subject_ids][:,col],cut,orient)
            peer=(votes*other).sum(0)/other.sum(0)
            foreign=vote(lx[:,col],cut,orient)
            weights=torch.ones_like(foreign)/source_count[:,None]
            class_n=(truth[None]==torch.arange(len(cls),device="cuda")[:,None]).double()@(1/source_count)
            weights/=class_n[truth,None]
            weights*=((truth[:,None]!=truth[qid][None])&(truth[:,None]!=labels[neg][None]))
            outside=(weights*foreign).sum(0)/weights.sum(0)
            fold_scores.append(torch.stack((accuracy,actual,same_prompt,source,peer,outside,discovery),1))
            fold_words.append(torch.stack((col,cut,orient),1))
        statistics.append(torch.stack(fold_scores,1))
        words.append(torch.stack(fold_words,1))
    measured=torch.cat(statistics)
    selected=torch.cat(words)
    qid,_,_,order,_=pairs.T
    rows=torch.cat((own[qid,None],truth[qid,None],order[:,None],measured.mean(1)),1).cpu().numpy()
    shared=set(splits["sketchy_1"])&set(splits["sketchy_2"])
    all_values=summarize(rows,list(range(len(cls))))
    private=summarize(rows,[i for i,c in enumerate(cls) if c not in shared])
    out=p/f"photo-questions-{split}.npz"
    np.savez_compressed(out,pairs=pairs.cpu().numpy(),per_fold=measured.cpu().numpy(),questions=selected.cpu().numpy(),
                        by_source=rows)
    result={"split":split,"seed":42,"eligible":len(rows),"queries":len(qi),"gallery":len(gi),"all":all_values,
            "private":private,"code_sha256":sha(Path(__file__)),"archive_sha256":sha(out)}
    (p/f"photo-questions-{split}.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result["all"]),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split",choices=("sketchy_1","sketchy_2"))
    main(parser.parse_args().split)
