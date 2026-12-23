"""Retrospective test of whether hard retrieval errors count by questions or by distinct nouns."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

from gain_budget import all_paths, sha
from geometry import neighbors, p, read


def maximum_matching(matrix):
    return maximum_bipartite_matching(csr_matrix(matrix),perm_type="column")


def decision(a,b):
    return float(a < b) + .5 * float(a==b)


def assess(eligible, model_a, observed, seed):
    contradicted = eligible & (model_a != observed)
    rival = eligible & ~contradicted
    left, right = contradicted.sum(), rival.sum()
    mleft, mright = (maximum_matching(contradicted)>=0).sum(), (maximum_matching(rival)>=0).sum()
    template = maximum_matching(eligible)
    ix = np.flatnonzero(template>=0)
    fixed_left = contradicted[ix,template[ix]].sum()
    fixed_right = len(ix)-fixed_left
    loc = np.flatnonzero(eligible)
    rng = np.random.default_rng(np.random.SeedSequence([42,int(seed)]))
    null = []
    for _ in range(4):
        simulated = np.zeros(eligible.size,dtype=bool)
        simulated[rng.permutation(loc)[:left]] = True
        a = simulated.reshape(eligible.shape)
        b = eligible & ~a
        null.append(decision((maximum_matching(a)>=0).sum(),(maximum_matching(b)>=0).sum()))
    return (left,right,mleft,mright,fixed_left,fixed_right,decision(mleft,mright),
            decision(left,right),decision(fixed_left,fixed_right),np.mean(null))


def make_summary(z,allowed,subset):
    records = z[subset]
    # Elements of each cell are one vote per source among the available redraws.
    arr = np.full((len(allowed),2,6),np.nan)
    for i,c in enumerate(allowed):
        for j in (0,1):
            group=records[(records[:,1]==c)&(records[:,2]==j)]
            if len(group):
                ids,inv,n=np.unique(group[:,0].astype(int),return_inverse=True,return_counts=True)
                win=group[:,9:13]
                extra=np.column_stack((win,win[:,0]-win[:,1],win[:,0]-win[:,2]))
                arr[i,j]=(extra/n[inv,None]).sum(0)/len(ids)
    count=np.isfinite(arr[:,:,0]).sum(0)
    out={"n":len(records),"classes_by_original_order":count.tolist()}
    if count.min()==0:
        return out
    def mean(a,ax):
        size=np.isfinite(a).sum(ax)
        result=np.full_like(np.nansum(a,ax),np.nan)
        return np.divide(np.nansum(a,ax),size,out=result,where=size>0)
    draws=np.random.default_rng(42).integers(len(allowed),size=(10000,len(allowed)))
    b=mean(arr[draws],1).mean(1)
    valid=np.isfinite(b).all(1)
    out["valid_bootstraps"]=int(valid.sum())
    low,high=np.quantile(b[valid],[.025,.975],axis=0)
    center=mean(arr,0).mean(0)
    for i,k in enumerate(("distinct_nouns","edge_count","fixed_disjoint","shuffled","vs_count","vs_disjoint")):
        out[k]=[float(center[i]),float(low[i]),float(high[i])]
    return out


@torch.inference_mode()
def main(split,shard):
    torch.manual_seed(42)
    torch.set_num_threads(1)
    splits=json.loads((p/"classes.json").read_bytes())
    cls=splits[split]
    ref=torch.load(p/f"gain-budget-{split}.pt",weights_only=True)
    gi,qi=ref["gallery_ids"].tolist(),ref["query_ids"].tolist()
    own,truth,lab=[ref[k].cuda() for k in ("source_ids_in_gallery","query_labels","gallery_labels")]
    yn,v,_=read("photo")
    sn,x,_=read("sketch")
    assert [yn[i] for i in gi]==[cls[j] for j in lab.tolist()]
    assert [sn[i] for i in qi]==[cls[j] for j in truth.tolist()]
    v,x=v[gi],x[qi]
    pt=torch.load(p/"photo.pt",weights_only=True).cuda()
    st=torch.load(p/"drawing.pt",weights_only=True).cuda()
    model=torch.jit.load("/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt",map_location="cuda").eval()
    tau=float(model.logit_scale.exp())
    del model
    photo,sketch=v@pt.T,x@st.T
    probs=(tau*photo).softmax(1)
    answers=np.load(p/f"prompt-switch-{split}.npz")
    table=torch.as_tensor(np.array_split(answers["fixed_pairs"],2)[shard],device="cuda")
    nn=neighbors(v)
    paths=all_paths("photo")
    fold=torch.tensor([hashlib.sha256(("42/"+Path(paths[i]).parent.name+"/"+Path(paths[i]).stem).encode()).digest()[0]%2
                       for i in gi],device="cuda")
    pools=[torch.as_tensor(sorted(j),device="cuda") for j in np.array_split(np.random.default_rng(42).permutation(len(pt)),2)]
    amounts,questions,yes,no,actual=[],[],[],[],[]
    for ids in table.split(64):
        qid,pos,neg,order,_=ids.T
        ix=nn[torch.stack((pos,neg),1)]
        mask=(ix!=pos[:,None,None])&(ix!=neg[:,None,None])&(ix!=own[qid,None,None])
        # Photo names may be shared across neighborhoods; the ID hash always assigns a photo to the same half.
        pooled=((mask.double()/mask.sum(2,keepdim=True))[...,None]*probs[ix]).sum(2).mean(1)
        a,b=[pool[pooled[:,pool].argsort(dim=1,descending=True,stable=True)[:,:12]].sort(1).values for pool in pools]
        ph=photo[ix]
        def gather_words(w):
            return ph.gather(3,w[:,None,None,:].expand(-1,2,ix.shape[2],-1))
        left,right=gather_words(a)[...,None],gather_words(b)[:,:,:,None,:]
        subject_pref=(left>right)|((left==right)&(a[:,:,None]<b[:,None,:])[:,None,None,:,:])
        halves=[]
        for k in (0,1):
            active=mask&(fold[ix]==k)
            margins=(subject_pref.int()*2-1)*active[...,None,None]
            halves.append(margins.sum(2).sign())
        stable=(halves[0]==halves[1])&(halves[0]!=0)
        valid=stable.all(1)&(halves[0][:,0]!=halves[0][:,1])
        if (lab[pos]!=truth[qid]).any() or (lab[neg]==truth[qid]).any():
            raise ValueError("Baseline pairs lost class identity")
        orientation=halves[0][:,0]>0
        q0,q1=sketch[qid[:,None],a][:,:,None],sketch[qid[:,None],b][:,None,:]
        obs=(q0>q1)|((q0==q1)&(a[:,:,None]<b[:,None,:]))
        va,dr,sk=valid.cpu().numpy(),orientation.cpu().numpy(),obs.cpu().numpy()
        for i,j in enumerate(qid.tolist()):
            amounts.append([int(own[j]),int(truth[j]),int(order[i]),*assess(va[i],dr[i],sk[i],qi[j])])
        questions.append(torch.stack((a,b),1).cpu().numpy())
        yes.append(va);no.append(dr);actual.append(sk)
    out=p/f"lexical-units-{split}-part{shard}.npz"
    np.savez_compressed(out,pairs=table.cpu().numpy(),rows=np.array(amounts),words=np.concatenate(questions),
                        eligible=np.packbits(np.concatenate(yes).reshape(len(table),-1),axis=1),
                        candidate=np.packbits(np.concatenate(no).reshape(len(table),-1),axis=1),
                        sketch=np.packbits(np.concatenate(actual).reshape(len(table),-1),axis=1))
    print(f"Saved {len(table)} fixed pairs",flush=True)


def merge(split):
    splits=json.loads((p/"classes.json").read_bytes())
    cls=splits[split]
    parts=[np.load(p/f"lexical-units-{split}-part{k}.npz") for k in (0,1)]
    data={key:np.concatenate([part[key] for part in parts]) for key in parts[0].files}
    if not np.array_equal(data["pairs"],np.load(p/f"prompt-switch-{split}.npz")["fixed_pairs"]):
        raise ValueError("Pair IDs differ from the existing panel")
    z=data["rows"]
    ids=list(range(len(cls)))
    shared=set(splits["sketchy_1"])&set(splits["sketchy_2"])
    private=[i for i,c in enumerate(cls) if c not in shared]
    nonempty=z[:,3]+z[:,4]>0
    tied=(z[:,3]==z[:,4])&nonempty
    sep=z[:,5]!=z[:,6]
    res={"all":make_summary(z,ids,np.ones(len(z),dtype=bool)),"nonempty":make_summary(z,ids,nonempty),
         "private":make_summary(z,private,np.isin(z[:,1],private)),
         "equal_edges":make_summary(z,ids,tied),"matching_ties":int((~sep).sum()),
         "median_eligible_questions":float(np.median(z[:,3]+z[:,4]))}
    res["split"],res["seed"],res["code_sha256"]=split,42,sha(Path(__file__))
    res["predeclared_pass_on_split"]=bool(res["all"]["vs_count"][1]>0 and res["all"]["vs_disjoint"][1]>0
                                         and tied.sum()>=100 and res["equal_edges"].get("distinct_nouns",[0])[0]>.5
                                         and res["private"]["vs_count"][0]>0)
    out=p/f"lexical-units-{split}.npz"
    np.savez_compressed(out,**data)
    res["archive_sha256"]=sha(out)
    (p/f"lexical-units-{split}.json").write_text(json.dumps(res,indent=2)+"\n")
    print(json.dumps(res["all"]),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split",choices=("sketchy_1","sketchy_2"))
    parser.add_argument("mode",choices=("0","1","merge"))
    args=parser.parse_args()
    if args.mode=="merge":
        merge(args.split)
    else:
        main(args.split,int(args.mode))
