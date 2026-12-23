"""Does independent evidence identify the right class after CLIP gives a wrong first name?"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from class_name_oracle import text_vectors
from gain_budget import sha
from geometry import p, read


def peer_queries(own,truth,seed=42):
    rng=np.random.default_rng(seed)
    source,inv,number=np.unique(own,return_inverse=True,return_counts=True)
    draws=[np.flatnonzero(inv==j) for j in range(len(source))]
    classes=np.array([truth[idx[0]] for idx in draws])
    output=np.zeros(len(own),dtype=np.int64)
    for c in np.unique(classes):
        ids=rng.permutation(np.flatnonzero(classes==c))
        for j,k in zip(ids,np.roll(ids,-1),strict=True):
            ll=draws[k][rng.permutation(len(draws[k]))]
            output[draws[j]]=np.resize(ll,len(draws[j]))
    assert np.all(own[output]!=own) and np.array_equal(truth[output],truth)
    return output


def match_pairs(nomination,truth,source):
    # One query per physical source per ordered confusion pair and state. Select by fixed random priority.
    a,b,margin=nomination[:,0].astype(int),nomination[:,1].astype(int),nomination[:,2]
    groups={}
    for j in np.random.default_rng(42).permutation(len(a)):
        if truth[j] not in (a[j],b[j]):continue
        key=(a[j],b[j])
        group=groups.setdefault(key,({},{}))
        group[int(truth[j]==a[j])].setdefault(source[j],int(j))
    result=[]
    for (a0,b0),(wrong,right) in sorted(groups.items()):
        if not wrong or not right:continue
        wr=np.array(list(wrong.values()),dtype=int)
        ok=np.array(list(right.values()),dtype=int)
        from scipy.optimize import linear_sum_assignment
        left,right_idx=linear_sum_assignment(np.abs(margin[wr,None]-margin[ok][None]))
        result.extend((wr[i],ok[k],a0,b0) for i,k in zip(left,right_idx,strict=True))
    if not result:raise ValueError("No same-ordered class comparisons to validate")
    return np.asarray(result)


def class_stats(values,group,keep):
    chosen=np.unique(group[keep])
    x=np.stack([values[keep & (group==c)].mean(0) for c in chosen])
    sample=np.random.default_rng(42).integers(len(chosen),size=(10000,len(chosen)))
    lo,hi=np.quantile(x[sample].mean(1),[.025,.975],axis=0)
    return chosen, np.stack((x.mean(0),lo,hi),axis=1)


def centered_null_basis(bank):
    z=bank.double()-bank.double().mean(0)
    _,s,vh=torch.linalg.svd(z,full_matrices=False)
    return vh[s>1e-9]


@torch.inference_mode()
def main(split):
    torch.manual_seed(42)
    torch.set_num_threads(1)
    splits=json.loads((p/"classes.json").read_bytes()); names=splits[split]
    text=[w.replace("_"," ") for w in names]
    archive=torch.load(p/f"gain-budget-{split}.pt",weights_only=True)
    qi,gi=archive["query_ids"].tolist(),archive["gallery_ids"].tolist()
    truth,labels,own=[archive[k].numpy() for k in ("query_labels","gallery_labels","source_ids_in_gallery")]
    cn,v,_=read("photo");qn,x,fl=read("sketch")
    if not np.array_equal(labels[own],truth) or [qn[i] for i in qi]!=[names[j] for j in truth]:
        raise ValueError("Source/object identities changed")
    x,fl,v=x[qi],fl[qi],v[gi]
    clip=torch.jit.load("/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt",map_location="cuda").eval()
    bank={}
    for key,fmt in (("drawing","a drawing of a {}."),("photo_a","a photo of a {}."),("photo_the","a photo of the {}.")):
        bank[key]=text_vectors(clip,[fmt.format(w) for w in text])
    del clip
    source_bank=bank["drawing"]
    probs=x@source_bank.T
    top,nom=probs.topk(2,dim=1)
    all_names=nom.cpu().numpy()
    a,b=nom.T
    y=torch.as_tensor(truth,device="cuda")
    nom_data=np.column_stack((all_names,(top[:,0]-top[:,1]).cpu().numpy()))
    pairs=match_pairs(nom_data,truth,own)
    peer=peer_queries(own,truth)
    basis=centered_null_basis(source_bank)
    x64=x.double()
    removed=(x64@basis.T)@basis
    residual=x64-removed
    validation=(residual@(source_bank.double()-source_bank.double().mean(0)).T).abs().max().item()
    if validation>1e-9:raise ValueError("Class contrast leaked into the residual")
    controls={}
    controls["original"]=top[:,1]-top[:,0]
    controls["flipped"]=((fl@source_bank.T)[torch.arange(len(qi)),b]-(fl@source_bank.T)[torch.arange(len(qi)),a])
    controls["peer_drawing"]=(x[peer]*(source_bank[b]-source_bank[a])).sum(1)
    controls["peer_as_photo"]=(v[own[peer]]*(bank["photo_the"][b]-bank["photo_the"][a])).sum(1)
    controls["source_photo"]=(v[own]*(bank["photo_the"][b]-bank["photo_the"][a])).sum(1)
    for key in ("photo_a","photo_the"):
        side=(bank[key][b]-bank[key][a]).double()
        controls[key]=(x64*side).sum(1)
        controls["removed_"+key]=(removed*side).sum(1)
        controls["residual_"+key]=(residual*side).sum(1)
        if not torch.allclose(controls[key],controls["removed_"+key]+controls["residual_"+key],atol=1e-10,rtol=0):
            raise ValueError("Readout identity failed")
    labels_arr=list(controls)
    arr=torch.stack([v.double() for v in controls.values()],1).cpu().numpy()
    ix,iy,head,foil=pairs.T
    def win(values):
        return (values>1e-9)+.5*(np.abs(values)<=1e-9)
    # Treat as a real independent decision: wrong-top1 queries need positive margins; correct-top1 queries need negative ones.
    margin_vote=.5*(win(arr[ix])+win(-arr[iy]))
    # Also check two-choice ordering after removing any constant offset per ordered label pair.
    comparison=win(arr[ix]-arr[iy])
    private_ids=[i for i,w in enumerate(names) if w not in (set(splits["sketchy_1"])&set(splits["sketchy_2"]))]
    result={}
    for name,mask in (("all",np.ones(len(pairs),dtype=bool)),("private",np.isin(head,private_ids)&np.isin(foil,private_ids))):
        if not mask.any():continue
        cats,stats=class_stats(margin_vote,head,mask)
        _,order_stats=class_stats(comparison,head,mask)
        result[name]={"pairs":int(mask.sum()),"first_names":len(cats),
                      "accuracy":{k:stats[i].tolist() for i,k in enumerate(labels_arr)},
                      "paired_order":{k:order_stats[i].tolist() for i,k in enumerate(labels_arr)}}
    draw_public=torch.load(p/"drawing.pt",weights_only=True).cuda()
    photo_public=torch.load(p/"photo.pt",weights_only=True).cuda()
    word=(x@draw_public.T).argmax(1).cpu().numpy()
    source_word=(v[own]@photo_public.T).argmax(1).cpu().numpy()
    unique_src,inv_src,n_src=np.unique(own,return_inverse=True,return_counts=True)
    wmean=1/n_src[inv_src]
    hist=[]
    for c in range(len(names)):
        mask=truth==c
        hist.append(np.bincount(word[mask],weights=wmean[mask],minlength=len(draw_public))/wmean[mask].sum())
    hist=np.stack(hist)
    own_c=np.arange(len(qi))
    outside=(hist.sum(0)[word]-hist[truth,word])/(len(names)-1)
    canonical=lambda s:" ".join(s.replace("_"," ").casefold().split())
    lex=json.loads((p/"words.json").read_bytes())
    pub_ids={canonical(s):i for i,s in enumerate(lex)}
    literal=np.array([pub_ids.get(canonical(names[c]),-1) for c in truth])
    masks={"direct_class_top1_wrong":all_names[:,0]!=truth,
           "literal_public_name_missed":(literal>=0)&(word!=literal)}
    repeat={}
    for key,mask in masks.items():
        z=np.column_stack((word==word[peer],word==source_word,word==source_word[peer],outside))
        means=[]
        for c in np.unique(truth[mask]):
            choose=mask&(truth==c)
            _,i,n=np.unique(own[choose],return_inverse=True,return_counts=True)
            means.append((z[choose]/n[i,None]).sum(0)/len(n))
        repeat[key]={"n":int(mask.sum()),"classes":len(means),"rates":np.mean(means,axis=0).tolist()}
    out=p/f"misnamed-query-{split}.npz"
    np.savez_compressed(out,panel=pairs,nomination=nom_data,controls=arr,arm_names=np.array(labels_arr),peer=peer,
                        public_words=word,photo_source_words=source_word,truth=truth,source=own,top2=all_names)
    res={"split":split,"seed":42,"queries":len(qi),"class_top1_original":float((all_names[:,0]==truth).mean()),
         "class_top2_original":float((all_names==truth[:,None]).any(1).mean()),"max_residual_leakage":validation,
         "mean_absolute_matched_nomination_margin_gap":float(np.abs(nom_data[ix,2]-nom_data[iy,2]).mean()),
         "panel_stats":result,"public_word_repeat":repeat,"repeat_rate_order":["distinct_same_class_drawing",
              "own_source_photo","distinct_same_class_photo","foreign_drawing"],
         "code_sha256":sha(Path(__file__)),"archive_sha256":sha(out)}
    (p/f"misnamed-query-{split}.json").write_text(json.dumps(res,indent=2)+"\n")
    print(json.dumps(res["panel_stats"]["all"]),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split",choices=("sketchy_1","sketchy_2"))
    main(parser.parse_args().split)
