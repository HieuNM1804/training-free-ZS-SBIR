"""Paired baseline diagnosis of image-by-word response to a fixed change of image scale."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from gain_budget import all_paths, sha
from geometry import p, read
from images import Images


def priority(path,seed_tag):
    return hashlib.sha256(f"42/{Path(path).parent.name}/{Path(path).name}/{seed_tag}".encode()).digest()


def get_plan(s):
    cls=json.loads((p/"classes.json").read_bytes())[s]
    obs=torch.load(p/f"gain-budget-{s}.pt",weights_only=True)
    gi,qi=obs["gallery_ids"].tolist(),obs["query_ids"].tolist()
    gnames,v,_=read("photo");sn,x,f=read("sketch")
    labels,truth,own=[obs[k].numpy() for k in ("gallery_labels","query_labels","source_ids_in_gallery")]
    assert [sn[i] for i in qi]==[cls[j] for j in truth] and [gnames[i] for i in gi]==[cls[j] for j in labels]
    v,x,f=v[gi],x[qi],f[qi]
    st,pt=[torch.load(p/f"{k}.pt",weights_only=True).cuda() for k in ("drawing","photo")]
    clip=torch.jit.load("/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt",map_location="cuda").eval()
    tau=float(clip.logit_scale.exp())
    photo=(tau*(v@pt.T)).softmax(1)
    queries=((tau*(x@st.T)).softmax(1)+(tau*(f@st.T)).softmax(1))/2
    gpaths0,qpaths0=all_paths("photo"),all_paths("sketch")
    gpaths=[gpaths0[i] for i in gi];qpaths=[qpaths0[i] for i in qi]
    chosen=[]
    groups=[]
    for c in range(len(cls)):
        sources=np.unique(own[truth==c])
        si=sorted(sources.tolist(),key=lambda j:priority(gpaths[j],"contrast-subject"))[:64]
        take=[min(np.flatnonzero(own==s0),key=lambda j:priority(qpaths[j],"contrast-redraw")) for s0 in si]
        init=len(chosen);chosen.extend(take)
        groups.append(np.arange(init,init+len(take)))
    chosen=np.array(chosen)
    query=queries[chosen]
    rival_cls=[]
    target=torch.as_tensor(labels,device="cuda")
    for j in range(0,len(chosen),160):
        ids=chosen[j:j+160]
        score=query[j:j+160]@photo.T
        score.masked_fill_(target[None]==torch.as_tensor(truth[ids],device="cuda")[:,None],-torch.inf)
        rival_cls.extend(labels[score.argmax(1).cpu().numpy()].tolist())
    partner=np.zeros((len(chosen),2),dtype=int)
    perm=np.zeros(len(chosen),dtype=int)
    for c,ids in enumerate(groups):
        shuffled=np.random.default_rng(np.random.SeedSequence([42,c])).permutation(ids)
        perm[shuffled]=np.roll(shuffled,1)
        for ii,j in enumerate(ids):
            partner[j,0]=ids[(ii+1)%len(ids)]
            other=groups[rival_cls[j]]
            code=int.from_bytes(priority(qpaths[chosen[j]],"rival-subject")[:8],"big")
            partner[j,1]=other[code%len(other)]
    top=query.argsort(dim=1,descending=True,stable=True)[:,:2].cpu().numpy()
    raw_q=(x[chosen]@st.T).cpu().numpy()
    raw_p=(v[own[chosen]]@pt.T).cpu().numpy()
    return clip,st,pt,chosen,own[chosen],truth[chosen],partner,perm,top,query.cpu().numpy(),photo[own[chosen]].cpu().numpy(),raw_q,raw_p,qpaths,gpaths


def read_scale(clip,paths,bank):
    dataset=Images(paths)
    loader=DataLoader(dataset,batch_size=160,num_workers=5,pin_memory=True,shuffle=False,prefetch_factor=2)
    output=[]
    for picture in loader:
        picture=picture.cuda(non_blocking=True)
        resized=F.interpolate(picture,size=(160,160),mode="bilinear",align_corners=False,antialias=True)
        canvas=picture.mean((2,3),keepdim=True).expand_as(picture).clone()
        canvas[:,:,32:192,32:192]=resized
        emb=F.normalize(clip.encode_image(canvas.half()).float(),dim=1)
        output.append((emb@bank.T).cpu().numpy())
    return np.concatenate(output)


@torch.inference_mode()
def part(s,shard):
    torch.manual_seed(42);torch.set_num_threads(1)
    clip,st,pt,sel,source,truth,pairs,perm,word,q,bank,gq,gp,qpaths,gpaths=get_plan(s)
    local=np.array_split(np.arange(len(sel)),2)[shard]
    sq=read_scale(clip,[qpaths[sel[j]] for j in local],st)
    sp=read_scale(clip,[gpaths[source[j]] for j in local],pt)
    out=p/f"scale-witness-{s}-part{shard}.npz"
    np.savez_compressed(out,local=local,sk_new=sq,ph_new=sp,source=source,query=sel,truth=truth,partners=pairs,perm=perm,
                        words=word,q=q,bank=bank,raw_q=gq,raw_p=gp)
    print(f"Encoded {len(local)} independent objects in both domains",flush=True)


def det(a,r,k,w,u):
    return a[r,w]*a[k,u]-a[r,u]*a[k,w]


def equal_orientation(x,y):
    # At identical readings orient neutrally. The Cauchy rounding bound is far below the recorded margins.
    return .5+.5*np.sign(x)*np.sign(y)


def summarize_rows(meas,mask,classes):
    present=np.unique(classes[mask]);out={}
    if not len(present):
        return {"pairs":0,"classes":0}
    block=np.array([[meas[k][mask&(classes==c)].mean() for k in meas] for c in present])
    draws=np.random.default_rng(42).integers(len(present),size=(10000,len(present)))
    b=block[draws].mean(1)
    def contrasts(z):
        return np.column_stack((z,z[:,0]-z[:,1],z[:,0]-z[:,2]))
    totals=contrasts(block.mean(0,keepdims=True))[0]
    lo,hi=np.quantile(contrasts(b),[.025,.975],axis=0)
    for i,k in enumerate(list(meas)+["over_other_subject","over_raw"]):
        out[k]=[float(totals[i]),float(lo[i]),float(hi[i])]
    return {"pairs":int(mask.sum()),"classes":len(present),"measures":out}


def merge(s):
    files=[np.load(p/f"scale-witness-{s}-part{k}.npz") for k in (0,1)]
    fm=files[0]
    for key in ("source","query","truth","partners","perm","words"):
        assert np.array_equal(fm[key],files[1][key])
    loc=np.concatenate([z["local"] for z in files])
    if not np.array_equal(loc,np.arange(len(loc))):raise ValueError("Missing objects")
    q0,p0=[fm[k].astype(np.float64) for k in ("raw_q","raw_p")]
    a=q0-np.concatenate([z["sk_new"] for z in files]).astype(np.float64)
    b=p0-np.concatenate([z["ph_new"] for z in files]).astype(np.float64)
    rows=np.arange(len(loc));pidx=fm["perm"];truth=fm["truth"]
    qs=fm["q"].astype(np.float64); ps=fm["bank"].astype(np.float64)
    output={}
    numbers={}
    for col,tag in enumerate(("same_class","rival_class")):
        k=fm["partners"][:,col]
        ref=fm["words"];w=ref[rows,0];u=ref[k,0].copy()
        same=u==w
        u[same]=ref[k[same],1]
        assert (u!=w).all()
        ad=det(a,rows,k,w,u);bd=det(b,rows,k,w,u)
        cp=det(b,pidx[rows],pidx[k],w,u)
        aa=det(q0,rows,k,w,u);bb=det(p0,rows,k,w,u)
        ad0=qs[rows,w]*qs[k,u]-qs[rows,u]*qs[k,w]
        bd0=ps[rows,w]*ps[k,u]-ps[rows,u]*ps[k,w]
        correct_raw=((qs[rows]-qs[k])*(ps[rows]-ps[k])).sum(1)
        measures={"actual":equal_orientation(ad,bd),"other_subject":equal_orientation(ad,cp),
                  "raw_logits":equal_orientation(aa,bb),"raw_probabilities":equal_orientation(ad0,bd0)}
        numbers[tag]=np.column_stack((w,u,ad,bd,cp,aa,bb,correct_raw))
        output[tag]={"all":summarize_rows(measures,np.ones(len(loc),bool),truth),
                     "raw_assignment_wrong":summarize_rows(measures,correct_raw<0,truth),
                     "public_nominees_shared":int(same.sum()),"matched_orientation_product_median":float(np.median(np.abs(ad*bd)))}
    out=p/f"scale-witness-{s}.npz"
    np.savez_compressed(out,source=fm["source"],query=fm["query"],partners=fm["partners"],permuted=fm["perm"],
                        truth=truth,delta_sketch=a.astype(np.float32),delta_photo=b.astype(np.float32),
                        raw_sketch=q0.astype(np.float32),raw_photo=p0.astype(np.float32),
                        **numbers)
    result={"split":s,"seed":42,"objects":len(loc),"classes":int(len(np.unique(truth))),"results":output,
            "code_sha256":sha(Path(__file__)),"archive_sha256":sha(out)}
    (p/f"scale-witness-{s}.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(output["rival_class"]["all"]),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split",choices=("sketchy_1","sketchy_2"))
    parser.add_argument("mode",choices=("0","1","merge"))
    args=parser.parse_args()
    if args.mode=="merge":merge(args.split)
    else:part(args.split,int(args.mode))
