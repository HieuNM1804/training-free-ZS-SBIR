"""Source-matched diagnosis of word-order stability across excluded classes and independent source folds."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import torch

from gain_budget import all_paths, sha
from geometry import p, read


PANELS=("alignment_from_other_classes","photo_margin","other_margin_matched","random","all_words")


def interval_by_classes(panel,events,keep,nclasses):
    pairs=events[keep]
    vals=panel[keep]
    # Both swapped folds contribute to each unordered target class pair.
    totals=np.zeros((nclasses,nclasses,vals.shape[1]))
    counts=np.zeros((nclasses,nclasses))
    np.add.at(totals,(pairs[:,0],pairs[:,1]),vals)
    np.add.at(counts,(pairs[:,0],pairs[:,1]),1.)
    c=np.unique(pairs)
    if len(c)<2:raise ValueError("Too few target classes")
    rng=np.random.default_rng(42)
    weights=rng.multinomial(len(c),np.ones(len(c))/len(c),size=10000)
    block=totals[c][:,c]; n=counts[c][:,c]
    d=np.einsum("bc,cd,bd->b",weights,n,weights,optimize=True)
    boot=np.einsum("bc,cdm,bd->bm",weights,block,weights,optimize=True)/d[:,None]
    mean=totals.sum((0,1))/counts.sum()
    def diff(x):
        return np.concatenate((x,x[...,0,None]-x[...,[1,2,3]]),axis=-1)
    center=diff(mean);lo,hi=np.quantile(diff(boot[d>0]),[.025,.975],axis=0)
    keys=PANELS+("over_photo_margin","over_matched_margin","over_random")
    return {k:[float(center[i]),float(lo[i]),float(hi[i])] for i,k in enumerate(keys)}


def per_source_stability(sk,ph,classes):
    per=[]
    rng=np.random.default_rng(42)
    for c in np.unique(classes):
        loc=np.flatnonzero(classes==c)
        s,pv=sk[loc],ph[loc]
        # Construct a uniform random cycle rather than allowing self-matches.
        order=rng.permutation(len(loc))
        partner=np.empty(len(loc),dtype=int)
        partner[order]=np.roll(order,1)
        i,j=np.triu_indices(len(loc),1)
        a=np.sign(s[i]-s[j])
        def agreement(other):
            b=np.sign(other[i]-other[j])
            return (.5+.5*a*b).mean(0)
        per.append(np.stack((agreement(pv),agreement(pv[partner]))))
    return np.stack(per)


def sign_stability(z,noise_floor):
    return z/np.maximum(noise_floor,1e-15)


@torch.inference_mode()
def main(split):
    torch.manual_seed(42)
    torch.set_num_threads(1)
    splits=json.loads((p/"classes.json").read_bytes())
    css=splits[split]; nclass=len(css)
    obs=torch.load(p/f"gain-budget-{split}.pt",weights_only=True)
    qi,gi=obs["query_ids"].tolist(),obs["gallery_ids"].tolist()
    own,truth,labels=[obs[k].numpy() for k in ("source_ids_in_gallery","query_labels","gallery_labels")]
    n,xp,_=read("photo");q,x,f=read("sketch")
    assert [n[i] for i in gi]==[css[j] for j in labels] and [q[i] for i in qi]==[css[j] for j in truth]
    ph,st=[torch.load(p/f"{key}.pt",weights_only=True).cuda() for key in ("photo","drawing")]
    s=((x[qi]@st.T).double()+(f[qi]@st.T).double())/2
    src,inv,number=np.unique(own,return_inverse=True,return_counts=True)
    all_ph=xp[np.asarray(gi)[src]]
    source_read=(all_ph@ph.T).double().cpu().numpy()
    photo_as_drawing=(all_ph@st.T).double().cpu().numpy()
    skin=torch.zeros((len(src),len(st)),device="cuda",dtype=torch.float64)
    skin.index_add_(0,torch.as_tensor(inv,device="cuda"),s)
    sketches=skin.cpu().numpy()/number[:,None]
    lab=labels[src]
    assert np.array_equal(lab[inv],truth)
    paths=all_paths("photo")
    fold=np.empty(len(src),dtype=np.int64)
    for c in range(nclass):
        def hashed(k):
            path=Path(paths[gi[src[k]]])
            return hashlib.sha256(f"42/{path.parent.name}/{path.stem}".encode()).digest()
        group=sorted(np.flatnonzero(lab==c).tolist(),key=hashed)
        fold[group[::2]],fold[group[1::2]]=0,1
    within=per_source_stability(sketches,source_read,lab)
    paired_classes=list(itertools.combinations(range(nclass),2))
    ii,jj=np.asarray(paired_classes).T
    class_stats=[]
    for side in (0,1):
        means=[];errs=[]
        for c in range(nclass):
            mask=(lab==c)&(fold==side)
            if mask.sum()<2:raise ValueError("Empty source fold")
            g=np.stack((sketches[mask],source_read[mask],photo_as_drawing[mask]))
            means.append(g.mean(1))
            errs.append(g.var(1,ddof=1)/mask.sum())
        avg=np.stack(means);error=np.stack(errs)
        d=avg[ii]-avg[jj]
        sd=np.sqrt(error[ii]+error[jj])
        trans=.5+.5*np.sign(d[:,0])*np.sign(d[:,1])
        z=sign_stability(np.abs(d[:,1]),sd[:,1])
        class_stats.append((d,trans,z))
    panels=[]; indices=[];choices=[]; raw_confusion=[]
    for side in (0,1):
        differences,correct,margin=class_stats[side]
        test_d,test_ok,_=class_stats[1-side]
        for k,(left,right) in enumerate(paired_classes):
            legal=(ii!=left)&(ii!=right)&(jj!=left)&(jj!=right)
            score=correct[legal].mean(0)
            rng=np.random.default_rng(np.random.SeedSequence([42,side,left,right]))
            tie=rng.permutation(len(st))
            keep_count=len(st)//4
            stable=tie[np.argsort(-score[tie],kind="stable")[:keep_count]]
            strong=np.argsort(-margin[k],kind="stable")[:keep_count]
            sorted_photo=np.argsort(margin[k],kind="stable")
            cells=np.array_split(sorted_photo,10)
            matched=np.concatenate([rng.choice(group,size=np.isin(stable,group).sum(),replace=False) for group in cells])
            random=rng.permutation(len(st))[:keep_count]
            selected=(stable,strong,matched,random,np.arange(len(st)))
            panels.append([test_ok[k,which].mean() for which in selected])
            indices.append((left,right,side))
            choices.append(np.stack(selected[:4]))
            raw_confusion.append((.5+.5*np.sign(test_d[k,2])*np.sign(test_d[k,1])).mean())
    vals=np.array(panels); labels_events=np.array(indices)
    all_rows=np.ones(len(vals),dtype=bool)
    shared=set(splits["sketchy_1"])&set(splits["sketchy_2"])
    private=np.array([css[i] not in shared and css[j] not in shared for i,j,_ in labels_events])
    diagnostics={"all":interval_by_classes(vals,labels_events,all_rows,nclass),
                 "private":interval_by_classes(vals,labels_events,private,nclass)}
    # True object pairing versus a different object in the same class.
    by_class=within.mean(2)
    draws=np.random.default_rng(42).integers(nclass,size=(10000,nclass))
    delta=by_class[:,0]-by_class[:,1]
    ci=np.quantile(delta[draws].mean(1),[.025,.975])
    out=p/f"word-invariance-{split}.npz"
    np.savez_compressed(out,fold=fold,subjects=src,classes=lab,within=within,events=labels_events,
                        metric_rows=vals,selected=np.stack(choices),class_stats=np.stack([t[1] for t in class_stats]))
    result={"split":split,"seed":42,"photos_with_sketch":len(src),"sketches":len(qi),"classes":nclass,
            "public_words":len(st),"quarter_size":len(st)//4,"class_pair_folds":len(vals),"panels":diagnostics,
            "within_class_source_vs_permuted":by_class.mean(0).tolist(),"paired_within_difference":[float(delta.mean()),
              float(ci[0]),float(ci[1])],"matched_photo_two_prompts":float(np.mean(raw_confusion)),
            "code_sha256":sha(Path(__file__)),"archive_sha256":sha(out)}
    (p/f"word-invariance-{split}.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result["panels"]["all"]),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split",choices=("sketchy_1","sketchy_2"))
    main(parser.parse_args().split)
