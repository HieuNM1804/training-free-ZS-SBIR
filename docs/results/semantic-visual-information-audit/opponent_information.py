"""Is jointly observable semantic evidence on a named rival pair lost by its exact global scalar projection?"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from gain_budget import all_paths, sha
from geometry import p, read


def ternary(bank, selected, refs, bits, halves):
    result=[]
    for ix in selected.split(192):
        match=(bank[ix]@bank[refs].T).topk(64,dim=1).indices
        ballot=bits[match]
        sub=halves[refs][match]
        signs=[]
        for h in (0,1):
            valid=sub==h
            signs.append((ballot*valid[...,None]).sum(1,dtype=torch.int32).sign())
        result.append(torch.where(signs[0]==signs[1],signs[0],0).to(torch.int8))
    return torch.cat(result)


def compare(a,b,q):
    return ((a*b.abs()-a.abs()*b)*q).sum(-1)


def win(z):
    return (z>1e-9).double()+.5*(z.abs()<=1e-9).double()


def bits_from(logit, left, right):
    a,b=logit[:,left,None],logit[:,None,right]
    # Equal scores use the same fixed ordering of the public vocabulary in both modalities.
    yes=(a>b)|((a==b)&(left[:,None]<right[None,:]))
    return (yes.to(torch.int8)*2-1).flatten(1)


@torch.inference_mode()
def fold_main(split,fold):
    torch.set_num_threads(1)
    torch.manual_seed(42)
    splits=json.loads((p/"classes.json").read_bytes())
    cls=splits[split]
    ref=torch.load(p/f"gain-budget-{split}.pt",weights_only=True)
    gi,qi=ref["gallery_ids"].tolist(),ref["query_ids"].tolist()
    own,truth,labels=[ref[k].cuda() for k in ("source_ids_in_gallery","query_labels","gallery_labels")]
    tn,v,_=read("photo")
    sn,x,_=read("sketch")
    if [tn[i] for i in gi]!=[cls[j] for j in labels.tolist()] or [sn[i] for i in qi]!=[cls[j] for j in truth.tolist()]:
        raise ValueError("Different class sequence")
    v,x=v[gi],x[qi]
    pt,st=[torch.load(p/f"{name}.pt",weights_only=True).cuda() for name in ("photo","drawing")]
    model=torch.jit.load("/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt",map_location="cuda").eval()
    tau=float(model.logit_scale.exp())
    del model
    paths=all_paths("photo")
    hashes=[hashlib.sha256(("42/"+Path(paths[i]).parent.name+"/"+Path(paths[i]).stem).encode()).digest() for i in gi]
    partitions=torch.as_tensor([a[0]%4 for a in hashes],device="cuda")
    half=torch.as_tensor([a[1]%2 for a in hashes],device="cuda")
    refs=(partitions==fold).nonzero().flatten()
    eligible=(partitions!=fold).nonzero().flatten()
    logits=v[refs]@pt.T
    mass=(tau*logits).softmax(1).double().mean(0)
    pools=[torch.as_tensor(sorted(j),device="cuda") for j in np.array_split(np.random.default_rng(42).permutation(len(pt)),2)]
    left,right=[w[mass[w].argsort(dim=0,descending=True,stable=True)[:32]].sort().values for w in pools]
    ref_bits=bits_from(logits,left,right)
    code=ternary(v,eligible,refs,ref_bits,half)
    all_q=bits_from(x@st.T,left,right)
    loc=torch.full((len(v),),-1,device="cuda",dtype=torch.long)
    loc[eligible]=torch.arange(len(eligible),device="cuda")
    table=torch.as_tensor(np.load(p/f"prompt-switch-{split}.npz")["fixed_pairs"],device="cuda")
    qid,pos,neg,_,_=table.T
    use=(loc[pos]>=0)&(loc[neg]>=0)&(loc[own[qid]]>=0)
    table=table[use]
    total_c=code.sum(0)
    total_a=code.abs().sum(0)
    example_error=0.
    diagnostics=[]
    margins=[]
    for t,tab in enumerate(table.split(120)):
        qid,pos,neg,_,_=tab.T
        i,j,src=loc[pos],loc[neg],loc[own[qid]]
        a,b=code[i].double(),code[j].double()
        y=all_q[qid].double()
        if t==0:
            subset=torch.arange(min(len(eligible),24),device="cuda")
            small=code[subset].double()
            matrix=compare(small[:,None,:],small[None,:,:],y[0])
            projection=((small*small.abs().mean(0)-small.abs()*small.mean(0))*y[0]).sum(1)
            example_error=float((matrix.mean(1)-projection).abs().max())
            if example_error>1e-9:
                raise ValueError("The analytic least-squares projection differs from full pair enumeration")
        direct=compare(a,b,y)
        # Subtract the sketch source from both sums on the gallery of this fold.
        sum_a=total_a-code[src].abs()
        sum_c=total_c-code[src]
        numerator=((a-b)*sum_a-(a.abs()-b.abs())*sum_c)*y
        projected=numerator.sum(1)/(len(eligible)-1)
        separate=((a-b)*y).sum(1)
        if not ((labels[pos]==truth[qid])&(labels[neg]!=truth[qid])).all():
            raise ValueError("Panel truth changed")
        # Select eight annotation-free competitors distinct from the candidates and exact source.
        rivals=[]
        for qrow,al,bl,sl in zip(qid.tolist(),i.tolist(),j.tolist(),src.tolist(),strict=True):
            draw=np.random.default_rng(np.random.SeedSequence([42,fold,qi[qrow]])).choice(len(eligible),11,replace=False)
            rivals.append([k for k in draw if k not in (al,bl,sl)][:8])
        c=code[torch.as_tensor(np.array(rivals),device="cuda")].double()
        bc=compare(b[:,None],c,y[:,None])
        ca=compare(c,a[:,None],y[:,None])
        strict=(direct[:,None]!=0)&(bc!=0)&(ca!=0)
        cycle=(direct[:,None].sign()==bc.sign())&(bc.sign()==ca.sign())&strict
        stats=torch.stack((win(direct),win(projected),win(separate),win(direct-projected),
                           cycle.double().mean(1),strict.double().mean(1),(direct>0).double()*(projected<0),
                           (direct<0).double()*(projected>0)),1)
        diagnostics.append(stats.cpu().numpy())
        margins.append(torch.stack((direct,projected,separate),1).cpu().numpy())
    out=p/f"opponent-{split}-fold{fold}.npz"
    np.savez_compressed(out,pairs=table.cpu().numpy(),scores=np.concatenate(diagnostics),margins=np.concatenate(margins),
                        question_words=torch.stack((left,right)).cpu().numpy(),projection_error=example_error)
    print(f"{len(table)} eligible pairs and {len(eligible)-1} active gallery images",flush=True)


def summarize(z,allowed):
    cube=np.full((len(allowed),2,8),np.nan)
    for i,c in enumerate(allowed):
        for j in (0,1):
            sub=z[(z[:,1]==c)&(z[:,2]==j)]
            if len(sub):
                ids,inv,n=np.unique(sub[:,0],return_inverse=True,return_counts=True)
                cube[i,j]=(sub[:,3:]/n[inv,None]).sum(0)/len(ids)
    def mean(a,ax):
        n=np.isfinite(a).sum(ax)
        if (n==0).any():
            raise ValueError("Missing a whole order stratum")
        return np.nansum(a,ax)/n
    point=mean(cube,0).mean(0)
    draws=np.random.default_rng(42).integers(len(allowed),size=(10000,len(allowed)))
    b=mean(cube[draws],1).mean(1)
    def delta(x):
        return np.concatenate((x,x[...,0,None]-x[...,[1,2]]),axis=-1)
    v=delta(point);lo,hi=np.quantile(delta(b),[.025,.975],axis=0)
    keys=("direct","projection","separate","cyclic_residual","strict_cycles","strict_triples",
          "direct_wins_projection_loses","direct_loses_projection_wins","over_projection","over_separate")
    return {k:[float(v[j]),float(lo[j]),float(hi[j])] for j,k in enumerate(keys)}


def merge(split):
    ref=torch.load(p/f"gain-budget-{split}.pt",weights_only=True,map_location="cpu")
    expected=np.load(p/f"prompt-switch-{split}.npz")["fixed_pairs"]
    counts=np.zeros(len(expected),dtype=int)
    scores=np.zeros((len(expected),8))
    max_error=0.
    files=[]
    for h in range(4):
        name=p/f"opponent-{split}-fold{h}.npz"
        part=np.load(name)
        ix=np.searchsorted(expected[:,0],part["pairs"][:,0])
        assert np.array_equal(expected[ix],part["pairs"])
        counts[ix]+=1
        scores[ix]+=part["scores"]
        max_error=max(max_error,float(part["projection_error"]))
        files.append(name)
    if counts.min()<1 or counts.max()>3:
        raise ValueError("Expected at least one external donor fold for every pair")
    scores/=counts[:,None]
    qid=expected[:,0]
    own,truth=ref["source_ids_in_gallery"].numpy(),ref["query_labels"].numpy()
    row=np.column_stack((own[qid],truth[qid],expected[:,3],scores))
    splits=json.loads((p/"classes.json").read_bytes())
    cls=splits[split]
    shared=set(splits["sketchy_1"])&set(splits["sketchy_2"])
    all_stats=summarize(row,list(range(len(cls))))
    private=summarize(row,[i for i,c in enumerate(cls) if c not in shared])
    passed=all_stats["over_projection"][1]>0 and all_stats["over_separate"][1]>0 and all_stats["strict_cycles"][0]>0
    passed=passed and private["over_projection"][0]>0 and private["over_separate"][0]>0
    archive=p/f"opponent-{split}.npz"
    np.savez_compressed(archive,pairs=expected,rows=row,fold_counts=counts)
    results={"split":split,"seed":42,"eligible":len(qid),"queries":len(ref["query_ids"]),
             "gallery":len(ref["gallery_ids"]),"all":all_stats,"private":private,"projection_error":max_error,
             "predeclared_pass_on_split":bool(passed),"code_sha256":sha(Path(__file__)),
             "archive_sha256":sha(archive),"fold_sha256":{f.name:sha(f) for f in files}}
    (p/f"opponent-{split}.json").write_text(json.dumps(results,indent=2)+"\n")
    print(json.dumps(all_stats),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split",choices=("sketchy_1","sketchy_2"))
    parser.add_argument("part",choices=("0","1","2","3","merge"))
    args=parser.parse_args()
    if args.part=="merge":
        merge(args.split)
    else:
        fold_main(args.split,int(args.part))
