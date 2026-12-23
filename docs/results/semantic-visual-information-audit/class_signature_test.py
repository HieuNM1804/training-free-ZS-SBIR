"""Class- and source-held diagnostic of public lexical witnesses and within-image co-occurrence."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from gain_budget import all_paths, sha
from geometry import p, read


def estimate_rates(matrix):
    return np.column_stack((matrix.max(1),(matrix.mean(1)>.5)+.5*(matrix.mean(1)==.5),matrix.mean(1)))


def matched_shuffle(vectors, labels, folds, seed):
    out=vectors.copy()
    rng=np.random.default_rng(seed)
    for c in np.unique(labels):
        for h in (0,1):
            ids=np.flatnonzero((labels==c)&(folds==h))
            a=vectors[ids]
            ix=np.argsort(rng.random(a.shape),axis=0,kind="stable")
            out[ids]=np.take_along_axis(a,ix,axis=0)
            if not np.array_equal(np.sort(out[ids],axis=0),np.sort(a,axis=0)):
                raise ValueError("Permutation changed within-class word marginals")
    return out


def report(records,truth,unique_only):
    choices=("any_vote","majority","average_vote","null_any","null_majority","null_average")
    res={}
    for direction,scope,card in records:
        key=f"{direction}_{scope}_{card}"
        z=records[(direction,scope,card)]
        subset=unique_only
        cs=np.unique(truth[subset])
        arr=np.stack([z[subset&(truth==c)].mean(0) for c in cs])
        boot=np.random.default_rng(42).integers(len(cs),size=(10000,len(cs)))
        def contrast(x):
            return np.concatenate((x,(x[...,0]-x[...,3])[...,None],(x[...,1]-x[...,4])[...,None]),axis=-1)
        lo,hi=np.quantile(contrast(arr[boot].mean(1)),[.025,.975],axis=0)
        point=contrast(arr.mean(0))
        res[key]={k:[float(point[i]),float(lo[i]),float(hi[i])] for i,k in enumerate((*choices,"delta_any","delta_majority"))}
    return res


@torch.inference_mode()
def main(split):
    torch.manual_seed(42);torch.set_num_threads(1)
    csets=json.loads((p/"classes.json").read_bytes());cls=csets[split]
    words=json.loads((p/"words.json").read_bytes())
    wordid={s.casefold().replace("_"," "):i for i,s in enumerate(words)}
    classword=np.array([wordid.get(s.casefold().replace("_"," "),-1) for s in cls])
    ref=torch.load(p/f"gain-budget-{split}.pt",weights_only=True)
    gi,qi=ref["gallery_ids"].tolist(),ref["query_ids"].tolist()
    lab,truth,own=[ref[k].numpy() for k in ("gallery_labels","query_labels","source_ids_in_gallery")]
    names,v,_=read("photo");sn,x,fl=read("sketch")
    assert [names[i] for i in gi]==[cls[j] for j in lab] and [sn[i] for i in qi]==[cls[j] for j in truth]
    v,x,fl=v[gi],x[qi],fl[qi]
    st,pt=[torch.load(p/f"{k}.pt",weights_only=True).cuda() for k in ("drawing","photo")]
    clip=torch.jit.load("/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt",map_location="cuda").eval()
    tau=float(clip.logit_scale.exp())
    del clip
    sd=x@st.T;rd=fl@st.T
    query=((tau*sd).softmax(1)+(tau*rd).softmax(1))/2
    target=v@pt.T;bank=(tau*target).softmax(1)
    gl=torch.as_tensor(lab,device="cuda")
    src,inv=np.unique(own,return_inverse=True)
    source_label=lab[src]
    rawq_paths=all_paths("sketch"); rawp_paths=all_paths("photo")
    def key(path,kind):
        return hashlib.sha256(("42/"+Path(path).parent.name+"/"+Path(path).name+"/"+kind).encode()).digest()
    representative=np.array([min(np.flatnonzero(inv==j),key=lambda ix:key(rawq_paths[qi[ix]],"representative")) for j in range(len(src))])
    folds=np.empty(len(src),dtype=np.int64)
    for c in range(len(cls)):
        members=sorted(np.flatnonzero(source_label==c),key=lambda j:key(rawp_paths[gi[src[j]]],"fold"))
        folds[members[::2]],folds[members[1::2]]=0,1
    sketch=((sd[representative].double()+rd[representative].double())/2).cpu().numpy()
    photo=target[src].double().cpu().numpy()
    competitor=[]
    for i in range(0,len(src),192):
        take=representative[i:i+192]
        score=query[take]@bank.T
        score.masked_fill_(gl[None]==torch.as_tensor(truth[take],device="cuda")[:,None],-torch.inf)
        competitor.extend(lab[score.argmax(1).cpu().numpy()].tolist())
    competitor=np.array(competitor)
    # Each question compares a real target object with another held-out object of the baseline rival class.
    alt=np.empty(len(src),dtype=np.int64)
    for i,(c,h) in enumerate(zip(competitor,folds,strict=True)):
        opts=np.flatnonzero((source_label==c)&(folds==h))
        seed=int.from_bytes(key(rawp_paths[gi[src[i]]],"foil")[:8],"big")
        alt[i]=opts[seed%len(opts)]
    records={}; all_ix=np.arange(len(src))
    for mode,(declaration,observation) in enumerate(((sketch,photo),(photo,sketch))):
        direction=("sketch_to_photo","photo_to_sketch")[mode]
        # Eight permutations to estimate the exact-marginal null; these permutations do not tune any score.
        null=[matched_shuffle(observation,source_label,folds,[42,mode,h]) for h in range(8)]
        for h in (0,1):
            training=folds!=h
            mus=np.stack([declaration[training&(source_label==c)].mean(0) for c in range(len(cls))])
            stds=np.stack([declaration[training&(source_label==c)].var(0,ddof=1) for c in range(len(cls))])
            ids=all_ix[folds==h]
            a,b=source_label[ids],competitor[ids]
            delta=mus[a]-mus[b]
            standardized=delta/np.maximum(np.sqrt((stds[a]+stds[b])/2),1e-12)
            # Class-pair-specific version of the class contrast removes words discriminating only unrelated classes.
            for scope in ("all_names","exclude_true_and_rival_names"):
                values=standardized.copy()
                if scope.startswith("exclude"):
                    j=np.arange(len(ids))
                    for arr in (classword[a],classword[b]):
                        values[j[arr>=0],arr[arr>=0]]=-np.inf
                chosen=np.argsort(-values,axis=1,kind="stable")[:,:16]
                for count in (1,4,16):
                    target_idx=chosen[:,:count]
                    def response(mat):
                        votes=mat[ids[:,None],target_idx]-mat[alt[ids,None],target_idx]
                        return estimate_rates((votes>0)+.5*(votes==0))
                    aligned=response(observation)
                    shuffled=np.stack([response(vv) for vv in null]).mean(0)
                    key0=(direction,scope,count)
                    if key0 not in records:records[key0]=np.zeros((len(src),6))
                    records[key0][ids]=np.column_stack((aligned,shuffled))
    all_stats=report(records,source_label,np.ones(len(src),dtype=bool))
    shared=set(csets["sketchy_1"])&set(csets["sketchy_2"])
    priv=np.array([(cls[a] not in shared) and (cls[b] not in shared) for a,b in zip(source_label,competitor,strict=True)])
    private=report(records,source_label,priv)
    archive=p/f"class-signature-{split}.npz"
    np.savez_compressed(archive,source_ids=src,query_ids=representative,classes=source_label,folds=folds,
                        foil_subject=alt,foil_class=competitor,**{"_".join(map(str,k)):v for k,v in records.items()})
    result={"split":split,"seed":42,"objects":len(src),"gallery":len(gi),"statistics":all_stats,"private":private,
            "code_sha256":sha(Path(__file__)),"archive_sha256":sha(archive)}
    (p/f"class-signature-{split}.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(all_stats["photo_to_sketch_exclude_true_and_rival_names_16"]),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split",choices=("sketchy_1","sketchy_2"))
    main(parser.parse_args().split)
