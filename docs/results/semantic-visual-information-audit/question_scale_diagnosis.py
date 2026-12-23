"""Is the RGB threshold shift global, noun-specific, or dependent on the source object?"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from gain_budget import sha
from geometry import p, read


def estimate_shifts(rgb, sketch):
    """Empirical median of paired shifts: valid for ordinal threshold decisions."""
    if rgb.shape != sketch.shape or len(rgb) == 0:
        raise ValueError("Expected matching calibration objects from other classes")
    return np.median(sketch-rgb, axis=0)


def summarize(records, classes):
    cube = np.full((len(classes),2,records.shape[1]-3),np.nan)
    for i,c in enumerate(classes):
        for k in range(2):
            rr=records[(records[:,1]==c)&(records[:,2]==k)]
            if len(rr):
                ids,inv,n=np.unique(rr[:,0],return_inverse=True,return_counts=True)
                cube[i,k]=(rr[:,3:]/n[inv,None]).sum(0)/len(ids)
    def mean(a,ax):
        n=np.isfinite(a).sum(ax)
        if np.min(n)==0:
            raise ValueError("Missing stratum")
        return np.nansum(a,ax)/n
    boot=np.random.default_rng(42).integers(len(classes),size=(10000,len(classes)))
    raw=mean(cube,0).mean(0);b=mean(cube[boot],1).mean(1)
    def extra(z):
        return np.concatenate((z,z[...,1:]-z[...,:1],(z[...,4]-z[...,3])[...,None],
                               (z[...,1]-z[...,2])[...,None]),axis=-1)
    central=extra(raw);low,hi=np.quantile(extra(b),[.025,.975],axis=0)
    keys=["raw","text_coordinate","text_common","picture_common","picture_word","other_redraw","matched_source",
          "delta_text_coordinate","delta_text_common","delta_picture_common","delta_picture_word","delta_other_redraw",
          "delta_matched","word_minus_common","text_word_minus_common"]
    return {k:[float(central[j]),float(low[j]),float(hi[j])] for j,k in enumerate(keys)}


@torch.inference_mode()
def main(split):
    torch.manual_seed(42)
    torch.set_num_threads(1)
    split_classes=json.loads((p/"classes.json").read_bytes())
    cls=split_classes[split]
    ref=torch.load(p/f"gain-budget-{split}.pt",weights_only=True)
    gi=ref["gallery_ids"].tolist()
    qi=ref["query_ids"].tolist()
    own,truth,labels=[ref[k].numpy() for k in ("source_ids_in_gallery","query_labels","gallery_labels")]
    names,v,_=read("photo")
    sketches,x,_=read("sketch")
    assert [names[i] for i in gi]==[cls[j] for j in labels]
    assert [sketches[i] for i in qi]==[cls[j] for j in truth]
    pt=torch.load(p/"photo.pt",weights_only=True).cuda()
    st=torch.load(p/"drawing.pt",weights_only=True).cuda()
    rgb=(v[gi]@pt.T).cpu().numpy().astype(np.float64)
    sk=(x[qi]@st.T).cpu().numpy().astype(np.float64)
    subject,inv,number=np.unique(own,return_inverse=True,return_counts=True)
    summed=np.zeros((len(subject),sk.shape[1]),dtype=np.float64)
    np.add.at(summed,inv,sk)
    object_mean=summed/number[:,None]
    # The noun under evaluation is excluded from the 600 public text anchor responses.
    pp=(pt@pt.T).double().cpu().numpy();ss=(st@st.T).double().cpu().numpy()
    delta=ss-pp
    np.fill_diagonal(delta,np.nan)
    text_word=np.nanmedian(delta,axis=0)
    text_common=np.median(text_word)
    fixed=np.load(p/f"photo-questions-{split}.npz")
    pair=fixed["pairs"]
    qid,pos,neg,order,_=pair.T
    qs=fixed["questions"]
    per_fold=np.empty((len(pair),2,7))
    a,b=truth[qid],labels[neg]
    assert np.array_equal(a,labels[pos]) and np.all(a!=b)
    readout_cache={}
    for c,d in np.unique(np.stack((np.minimum(a,b),np.maximum(a,b)),1),axis=0):
        take=(labels[subject]!=c)&(labels[subject]!=d)
        readout_cache[(int(c),int(d))]=estimate_shifts(rgb[subject[take]],object_mean[take])
    for i in range(len(pair)):
        j=qid[i]
        off=readout_cache[(min(a[i],b[i]),max(a[i],b[i]))]
        for k in (0,1):
            word,bound,orientation=qs[i,k]
            word=int(word)
            companion=sk[j,word] if number[inv[j]]<=1 else (summed[inv[j],word]-sk[j,word])/(number[inv[j]]-1)
            # The same-source correction uses a different drawing for the control, and the evaluated drawing for its identity bound.
            other_shift=companion-rgb[own[j],word]
            source_shift=sk[j,word]-rgb[own[j],word]
            offsets=np.array((0., text_word[word], text_common, np.median(off),off[word],other_shift,source_shift))
            margin=(sk[j,word]-(bound+offsets))*orientation
            per_fold[i,k]=(margin>0)+.5*(margin==0)
    # Baseline is exactly the preceding held-out-questions experiment.
    comparator=fixed["per_fold"][:,:,1]
    if not np.array_equal(per_fold[:,:,0],comparator):
        raise ValueError("Original sketch votes changed")
    if not np.array_equal(per_fold[:,:,6],fixed["per_fold"][:,:,3]):
        raise ValueError("Matched-source identity failed")
    enough=number[inv[qid]]>1
    # Report a separately masked same-source estimate for sources with two or more redraws.
    records=np.column_stack((own[qid],a,order,per_fold.mean(1)))
    shared=set(split_classes["sketchy_1"]) & set(split_classes["sketchy_2"])
    full=summarize(records,list(range(len(cls))))
    private=summarize(records,[i for i,c in enumerate(cls) if c not in shared])
    enough_detail=summarize(records[enough],list(range(len(cls))))
    out=p/f"question-scale-{split}.npz"
    np.savez_compressed(out,rows=records,per_fold=per_fold,eligible_redraw= enough)
    result={"split":split,"seed":42,"eligible":len(pair),"with_other_redraw":int(enough.sum()),
            "all":full,"private":private,"redraw_available":enough_detail["delta_other_redraw"],
            "code_sha256":sha(Path(__file__)),"archive_sha256":sha(out)}
    (p/f"question-scale-{split}.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(full),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split",choices=("sketchy_1","sketchy_2"))
    main(parser.parse_args().split)
