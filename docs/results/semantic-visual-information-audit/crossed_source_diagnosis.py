"""Cross the photo and redraw source identities in the matched-source diagnostic."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from gain_budget import sha
from geometry import p, read

NAMES=("sketch","own_redraw_and_own_photo","class_peer_matched","class_peer_crossed",
       "own_redraw_peer_photo","peer_redraw_own_photo","outside_class_matched","outside_class_crossed")


def response(value,orientation):
    return np.where(value*orientation>0,1.,np.where(value*orientation<0,0.,.5))


def expected_at_threshold(s,r,t,orient):
    """All subject pairs without replacement, evaluated by counting rather than sampling."""
    base=response(r-s-t,orient)
    ordered=np.sort(r)
    cut=t+s
    lo=np.searchsorted(ordered,cut,"left")
    hi=np.searchsorted(ordered,cut,"right")
    count=(len(r)-hi+.5*(hi-lo)).sum()
    if orient<0:
        count=len(r)**2-count
    elif orient==0:
        count=.5*len(r)**2
    return np.mean(base),(count-base.sum())/(len(r)*(len(r)-1))


def summarize(rows,allowed):
    cube=np.full((len(allowed),2,len(NAMES)),np.nan)
    for i,c in enumerate(allowed):
        for k in range(2):
            sub=rows[(rows[:,1]==c)&(rows[:,2]==k)]
            if len(sub):
                ids,inv,n=np.unique(sub[:,0],return_inverse=True,return_counts=True)
                cube[i,k]=(sub[:,3:]/n[inv,None]).sum(0)/len(ids)
    def mean(z,ax):
        n=np.isfinite(z).sum(ax)
        if (n==0).any():raise ValueError("Missing order stratum")
        return np.nansum(z,ax)/n
    idx=np.random.default_rng(42).integers(len(allowed),size=(10000,len(allowed)))
    def contrasts(x):
        return np.concatenate((x,(x[...,1]-x[...,2])[...,None],(x[...,2]-x[...,3])[...,None],
                               (x[...,2]-x[...,6])[...,None],(x[...,6]-x[...,7])[...,None]),axis=-1)
    mid=contrasts(mean(cube,0).mean(0))
    lo,hi=np.quantile(contrasts(mean(cube[idx],1).mean(1)),[.025,.975],axis=0)
    keys=NAMES+("own_minus_other_matched","pairing_given_class","class_minus_outside","pairing_outside")
    return {k:[float(mid[j]),float(lo[j]),float(hi[j])] for j,k in enumerate(keys)}


@torch.inference_mode()
def main(split):
    torch.manual_seed(42)
    torch.set_num_threads(1)
    splits=json.loads((p/"classes.json").read_bytes())
    cls=splits[split]
    meta=torch.load(p/f"gain-budget-{split}.pt",weights_only=True)
    own,truth,labels=[meta[k].numpy() for k in ("source_ids_in_gallery","query_labels","gallery_labels")]
    qi,gi=meta["query_ids"].tolist(),meta["gallery_ids"].tolist()
    tn,v,_=read("photo");sn,x,_=read("sketch")
    assert [tn[i] for i in gi]==[cls[j] for j in labels] and [sn[i] for i in qi]==[cls[j] for j in truth]
    pt,st=[torch.load(p/f"{name}.pt",weights_only=True).cuda() for name in ("photo","drawing")]
    rgb=(v[gi]@pt.T).double().cpu().numpy()
    sk=(x[qi]@st.T).double().cpu().numpy()
    source,inv,n=np.unique(own,return_inverse=True,return_counts=True)
    sums=np.zeros((len(source),sk.shape[1]))
    np.add.at(sums,inv,sk)
    means=sums/n[:,None]
    by_class=[np.flatnonzero(labels[source]==i) for i in range(len(cls))]
    qfile=np.load(p/f"photo-questions-{split}.npz")
    original=np.load(p/f"question-scale-{split}.npz")
    table=qfile["pairs"]
    keep=n[inv[table[:,0]]]>1
    qs=qfile["questions"][keep]
    table=table[keep];qid=table[:,0]
    scores=np.empty((len(qid),2,len(NAMES)))
    # The outside-class result depends on noun, threshold and orientation and uses no query identity information.
    for i,(j,pos,neg,_,_) in enumerate(table):
        query_class=truth[j];foil_class=labels[neg];si=inv[j];rgb0=own[j]
        pool=by_class[query_class]
        pool=pool[(source[pool]!=rgb0)&(source[pool]!=pos)&(source[pool]!=neg)]
        assert len(pool)>1
        for k,(word,cut,orient) in enumerate(qs[i]):
            word=int(word);shift=cut-sk[j,word]
            draw0=(sums[si,word]-sk[j,word])/(n[si]-1)
            rr=rgb[source[pool],word]
            ss=means[pool,word]
            ma,cr=expected_at_threshold(ss,rr,shift,orient)
            other=[expected_at_threshold(means[ids,word],rgb[source[ids],word],shift,orient)
                   for cc,ids in enumerate(by_class) if cc!=query_class and cc!=foil_class]
            om,oc=np.mean(other,axis=0)
            scores[i,k]=[response(-shift,orient),response(rgb[rgb0,word]-draw0-shift,orient),ma,cr,
                         np.mean(response(rr-draw0-shift,orient)),
                         np.mean(response(rgb[rgb0,word]-ss-shift,orient)),om,oc]
    if not np.array_equal(scores[:,:,0],original["per_fold"][keep,:,0]):
        raise ValueError("Raw choices differ")
    if not np.array_equal(scores[:,:,1],original["per_fold"][keep,:,5]):
        raise ValueError("Matched-source choices differ")
    rows=np.column_stack((own[qid],truth[qid],table[:,3],scores.mean(1)))
    shared=set(splits["sketchy_1"])&set(splits["sketchy_2"])
    result={"split":split,"seed":42,"eligible":len(table),"total_fixed_pairs":len(keep),
            "all":summarize(rows,list(range(len(cls)))),
            "private":summarize(rows,[i for i,c in enumerate(cls) if c not in shared]),
            "code_sha256":sha(Path(__file__))}
    archive=p/f"crossed-sources-{split}.npz"
    np.savez_compressed(archive,pairs=table,per_fold=scores,rows=rows)
    result["archive_sha256"]=sha(archive)
    (p/f"crossed-sources-{split}.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result["all"]),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split",choices=("sketchy_1","sketchy_2"))
    main(parser.parse_args().split)
