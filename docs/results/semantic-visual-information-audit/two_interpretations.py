"""A capacity and randomization control for one bit selecting between two whole semantic interpretations."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from class_name_oracle import contrast
from gain_budget import replay, sha
from geometry import p, read


def dyadic_permutation(n):
    rng=np.random.default_rng(42)
    order=np.arange(n)
    lower=2
    while lower<n:
        upper=min(2*lower,n)
        order[lower:upper]=rng.permutation(order[lower:upper])
        lower=upper
    return order


@torch.inference_mode()
def compute(split,shard):
    torch.manual_seed(42)
    torch.set_num_threads(1)
    cls=json.loads((p/"classes.json").read_bytes())[split]
    archive=torch.load(p/f"gain-budget-{split}.pt",weights_only=True)
    qi,gi=archive["query_ids"].tolist(),archive["gallery_ids"].tolist()
    qt,gt=archive["query_labels"],archive["gallery_labels"]
    yn,v,_=read("photo");sn,x,flip=read("sketch")
    assert [yn[i] for i in gi]==[cls[j] for j in gt] and [sn[i] for i in qi]==[cls[j] for j in qt]
    st,pt=[torch.load(p/f"{k}.pt",weights_only=True).cuda() for k in ("drawing","photo")]
    clip=torch.jit.load("/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt",map_location="cuda").eval()
    tau=float(clip.logit_scale.exp())
    del clip
    bank=(tau*(v[gi]@pt.T)).softmax(1).T.contiguous()
    q0=(tau*(x[qi]@st.T)).softmax(1)
    q1=(tau*(flip[qi]@st.T)).softmax(1)
    q=(q0+q1)/2
    lexicon=pt.double()@pt.double().T
    perm=torch.as_tensor(dyadic_permutation(len(pt)),device="cuda")
    k=200 if split=="sketchy_2" else len(gi)
    vals=torch.linspace(.75,-.75,k)
    feat=torch.stack((vals,(1-vals.square()).sqrt()),1)
    unit=torch.tensor([[1.,0.]])
    pivot=(len(qi)//2//192)*192
    ids=np.arange(pivot) if shard==0 else np.arange(pivot,len(qi))
    rows={k:[] for k in ("semantic","group_a","group_b","shuffle_a","shuffle_b")}
    details=[]
    for off in range(0,len(ids),192):
        ix=ids[off:off+192]
        query=q[ix]
        rank=query.argsort(dim=1,descending=True,stable=True)
        a,b=rank[:,:2].T
        side=(lexicon[a]>lexicon[b])|((lexicon[a]==lexicon[b])&(a<b)[:,None])
        rr=torch.arange(len(ix),device="cuda")
        if not side[rr,a].all() or side[rr,b].any():raise ValueError("A nominee crossed sides")
        scrambled=side.gather(1,rank)[:,perm]
        scrambled=torch.zeros_like(side).scatter_(1,rank,scrambled)
        details.append(torch.stack((a,b,(side*query).sum(1),(scrambled*query).sum(1),
                                    (side*q0[ix]).sum(1),(side*q1[ix]).sum(1)),1).double().cpu().numpy())
        # The per-branch query normalization is constant across every photo.
        arms=(query,query*side,query*(~side),query*scrambled,query*(~scrambled))
        for name,cand in zip(rows,arms,strict=True):
            ranked=(cand@bank).topk(k,dim=1).indices
            rows[name].append(replay(ranked,qt[ix],gt,split,unit,feat))
    yield_data={k:torch.cat(v).numpy() for k,v in rows.items()}
    if not np.array_equal(yield_data["semantic"],archive["original_KD"]["semantic"][ids].numpy()):
        raise ValueError("Full raw KD endpoint failed")
    out=p/f"two-interpretations-{split}-part{shard}.npz"
    np.savez_compressed(out,query_ids=ids,labels=qt[ids].numpy(),partition=np.concatenate(details),**yield_data)
    print(f"Saved {len(ids)} queries",flush=True)


def summarize(split):
    ref=json.loads((p/f"gain-budget-{split}.json").read_bytes())
    shards=[np.load(p/f"two-interpretations-{split}-part{i}.npz") for i in (0,1)]
    raw={k:np.concatenate([s[k] for s in shards]) for k in shards[0].files}
    n=ref["queries"];rr=np.arange(n)
    if not np.array_equal(raw["query_ids"],rr):raise ValueError("Missing full split")
    views=raw["partition"];base=raw["semantic"];labels=raw["labels"]
    arms={"semantic":base};ids={}
    for name in ("group","shuffle"):
        a,b=raw[name+"_a"],raw[name+"_b"]
        full=np.stack((a,b,base),1)
        def best(table):
            precision=np.where(table[:,:,0]==table[:,:,0].max(1,keepdims=True),table[:,:,1],-np.inf)
            return precision.argmax(1)
        binary=best(full[:,:2]); any_option=best(full)
        arms[name+"_always_a"]=a
        arms[name+"_larger_mass"]=full[rr,(views[:,2 if name=="group" else 3]<.5).astype(int)]
        arms[name+"_oracle"]=full[rr,binary]
        arms[name+"_oracle_or_unchanged"]=full[rr,any_option]
        if name=="group":
            arms["group_flip_mass"]=full[rr,(views[:,5]<.5).astype(int)]
        low=np.minimum(a[:,0],b[:,0]).mean()
        weight=np.abs(a[:,0]-b[:,0]).mean()
        ids[name]={"needed_for_4":float((base[:,0].mean()+.04-low)/weight),
                   "needed_for_5":float((base[:,0].mean()+.05-low)/weight),
                   "oracle_chose_a":float((binary==0).mean()),"oracle_kept_unchanged":float((any_option==2).mean())}
    out=p/f"two-interpretations-{split}.npz"
    np.savez_compressed(out,**raw)
    quant=np.quantile(np.abs(views[:,2]-views[:,3]),[.5,.95])
    result={"split":split,"seed":42,"queries":n,"gallery":ref["gallery"],"metrics":{k:(100*v.mean(0)).tolist() for k,v in arms.items()},
            "oracle_comparison_with_scramble":contrast(arms["group_oracle_or_unchanged"],arms["shuffle_oracle_or_unchanged"],labels),
            "group_vs_shuffle_without_abstention":contrast(arms["group_oracle"],arms["shuffle_oracle"],labels),
            "oracle_weights":ids,"real_shuffle_mass_delta_p50_and_p95":quant.tolist(),
            "text_sha256":sha(p/"photo.pt"),"code_sha256":sha(Path(__file__)),"kd_sha256":sha(p/"kd_eval.py"),"archive_sha256":sha(out)}
    (p/f"two-interpretations-{split}.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result["metrics"]),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split",choices=("sketchy_1","sketchy_2"))
    parser.add_argument("part",choices=("0","1","merge"))
    args=parser.parse_args()
    if args.part=="merge":summarize(args.split)
    else:compute(args.split,int(args.part))
