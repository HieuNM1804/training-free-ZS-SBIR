"""Separate top-word evidence from relations among the other seven candidates."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import normalize

from gain_budget import replay, sha
from geometry import p, read
from semantic_contrast_sign_strength import realize
from semantic_measurement_budget import SEED, ContrastSpace, as_unit, pair_contrast
from semantic_measurement_target import GroupTable, gallery_halves


MODES = {"peer":("pivot","rivals","plane","all"), "subjects":("pivot","rivals","plane","top2","all"),
         "public":("pivot","plane","all"), "self":("pivot","plane","all")}


def one_constraint(unit, original_length, design, target, text, scale):
    dn = design.norm(dim=1,keepdim=True)
    if dn.min().item()<1e-8:
        raise ValueError("Degenerate pooled text direction")
    axis = design/dn
    requested = target/dn
    coeff = requested.clamp(-1.,1.)
    residual = unit - (unit*axis).sum(1,keepdim=True)*axis
    residual_length = residual.norm(dim=1,keepdim=True)
    if residual_length.min().item()<1e-9:
        raise ValueError("Ambiguous closest unit direction")
    corrected = coeff*axis + (1-coeff.square()).clamp_min(0.).sqrt()*residual/residual_length
    bad = requested.abs().flatten()>1.+1e-10
    if (corrected.norm(dim=1)-1).abs().max().item()>1e-8:
        raise ValueError("Correction must preserve the unit sphere")
    if (~bad).any() and ((corrected*design).sum(1,keepdim=True)-target)[~bad].abs().max().item()>1e-8:
        raise ValueError("The scalar measurement was lost")
    return (scale*((corrected*original_length).float()@text.T)).softmax(1),bad.cpu().numpy()


def components(space, views, lengths, refs, modes, text, scale):
    probabilities = {k:[] for k in modes}
    failures = {k:0 for k in modes}
    for unit,old_length,ref in zip(views,lengths,refs,strict=True):
        native = space.design.mT @ unit.unsqueeze(-1)
        target = space.measurement @ ref.unsqueeze(-1)
        collective = target.mean(1,keepdim=True)-native.mean(1,keepdim=True)
        if (target-((native+collective)+(target-collective)-native)).abs().max().item()>1e-12:
            raise ValueError("Additive decomposition failed")
        for key in modes:
            if key in ("plane","top2"):
                axis = space.design.mean(2) if key=="plane" else space.design[:,:,0]
                scalar = target.mean(1) if key=="plane" else target[:,0]
                prob,bad = one_constraint(unit,old_length,axis,scalar,text,scale)
            else:
                wanted = {"pivot":native+collective, "rivals":target-collective, "all":target}[key]
                prob,bad = realize(space,unit,old_length,wanted,text,scale)
            probabilities[key].append(prob)
            failures[key] += int(bad.sum())
    return {k:(views[0]+views[1])/2 for k,views in probabilities.items()},failures


@torch.inference_mode()
def run_part(split,part):
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.set_num_threads(1)
    meta = torch.load(p/f"gain-budget-{split}.pt",map_location="cpu",weights_only=True)
    with np.load(p/f"measurement-budget-{split}.npz",allow_pickle=False) as parent:
        peer_ids = parent["photo_reference_ids"][:,1]
        checked_words = parent["word_ids"]
        expected_raw,expected_peer,expected_native = parent["semantic"],parent["7_peer"],parent["7_same_sketch"]
    qi,gi = meta["query_ids"].numpy(),meta["gallery_ids"].numpy()
    own = meta["source_ids_in_gallery"].numpy()
    y,labels = meta["query_labels"],meta["gallery_labels"]
    _,sketches,flips=read("sketch")
    _,photos,_=read("photo")
    xbank,fbank,image=sketches[qi],flips[qi],photos[gi]
    unit_image=normalize(image.double(),dim=1)
    drawing,photo=[torch.load(p/f"{n}.pt",weights_only=True).cuda() for n in ("drawing","photo")]
    clip=torch.jit.load("/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt",map_location="cuda").eval()
    scale=float(clip.logit_scale.exp())
    del clip
    baseline=((scale*(xbank@drawing.T)).softmax(1)+(scale*(fbank@drawing.T)).softmax(1))/2
    gallery=(scale*(image@photo.T)).softmax(1)
    public_key=gallery.argmax(1).cpu()
    matrix=gallery.T.contiguous()
    folds=gallery_halves(gi)
    has_source=np.zeros(len(gi),dtype=bool)
    has_source[np.unique(own)]=True
    cpu_images=unit_image.cpu()
    groups=[{"subjects":GroupTable(cpu_images,labels,(folds!=h)&has_source,int(labels.max())+1),
             "public":GroupTable(cpu_images,public_key,folds!=h,601)} for h in (0,1)]
    col=[torch.as_tensor(np.flatnonzero(folds==h),device="cuda") for h in (0,1)]
    half_matrix=[gallery[c].T.contiguous() for c in col]
    short="sketchy_2"==split
    cutoff=200 if short else len(gi)
    level=torch.linspace(.75,-.75,cutoff)
    feats=torch.stack((level,(1-level.square()).sqrt()),dim=1)
    vector=torch.tensor([[1.,0.]])
    cut=(len(qi)//2//192)*192
    indices=np.arange(cut) if part==0 else np.arange(cut,len(qi))
    saved={}
    bad_totals={}
    for offset in range(0,len(indices),192):
        ids=indices[offset:offset+192]
        q=baseline[ids]
        words=q.argsort(dim=1,descending=True,stable=True)[:,:8]
        if not np.array_equal(words.cpu().numpy(),checked_words[ids]):
            raise ValueError("Different query nominations")
        space=ContrastSpace(words,drawing,photo)
        x,xlen=as_unit(xbank[ids])
        f,flen=as_unit(fbank[ids])
        views,lengths=(x,f),(xlen,flen)
        peer=unit_image[peer_ids[ids]]
        raw=q@matrix
        scores={"semantic":raw}
        def prepare(group,refs):
            pp,bb=components(space,views,lengths,refs,MODES[group],drawing,scale)
            for key,value in bb.items():
                name=group+"_"+key
                bad_totals[name]=bad_totals.get(name,0)+value
            return pp
        for group,refs in (("peer",(peer,peer)),("self",views)):
            for key,prob in prepare(group,refs).items():
                scores[group+"_"+key]=prob@matrix
        for group in ("subjects","public"):
            for key in MODES[group]:
                scores[group+"_"+key]=torch.empty_like(raw)
        for h in (0,1):
            subject=groups[h]["subjects"]
            subtract=torch.as_tensor(folds[own[ids]]!=h,device="cuda")
            avg,n=subject.excluding_source(y[ids].cuda(),unit_image[own[ids]],subtract)
            tab=groups[h]["public"]
            nominee=words[:,0]
            for group,ref,count in (("subjects",avg,n),("public",tab.means[nominee],tab.counts[nominee])):
                for key,prob in prepare(group,(ref,ref)).items():
                    scores[group+"_"+key][:,col[h]]=torch.where((count>0)[:,None],prob@half_matrix[h],raw[:,col[h]])
        for key,score in scores.items():
            order=score.topk(cutoff,dim=1).indices
            kd=replay(order,y[ids],labels,split,vector,feats).numpy()
            saved.setdefault(key,[]).append(kd)
        for key,expected in (("semantic",expected_raw),("peer_all",expected_peer),("self_all",expected_native)):
            if not np.array_equal(saved[key][-1],expected[ids]):
                raise ValueError("Original per-sketch KD output differs for "+key)
    result=p/f"measurement-balance-{split}-part{part}.npz"
    np.savez_compressed(result,query_ids=indices,labels=y[indices].numpy(),code_sha=np.array(sha(Path(__file__))),
                        bad_json=np.array(json.dumps(bad_totals)),**{k:np.concatenate(v) for k,v in saved.items()})
    print(json.dumps({"rows":len(indices),"sha256":sha(result)}),flush=True)


def merge(split):
    shards=[np.load(p/f"measurement-balance-{split}-part{j}.npz",allow_pickle=False) for j in (0,1)]
    code=sha(Path(__file__))
    if any(part["code_sha"].item()!=code for part in shards):
        raise ValueError("Unmatched shard code")
    data={k:np.concatenate([part[k] for part in shards]) for k in shards[0].files if k not in ("code_sha","bad_json")}
    old=json.loads((p/f"measurement-target-{split}.json").read_bytes())
    if not np.array_equal(data["query_ids"],np.arange(old["queries"])):
        raise ValueError("The official full split was not scored")
    with np.load(p/f"measurement-target-{split}.npz",allow_pickle=False) as check:
        for name,expected in (("subjects_all","known_class_subjects"),("public_all","public_first")):
            if not np.array_equal(data[name],check[expected]):
                raise ValueError("Cross-fitted parent KD scores are not identical for "+name)
    labels,base=data["labels"],data["semantic"]
    modes=[origin+"_"+mode for origin,mm in MODES.items() for mode in mm]
    metrics={k:(100*data[k].mean(0)).tolist() for k in ("semantic",*modes)}
    diffs={k:pair_contrast(data[k],base,labels) for k in modes}
    attrib={}
    for origin in ("subjects","peer"):
        pivot,rivals,full=[data[origin+"_"+k] for k in ("pivot","rivals","all")]
        a=((pivot-base)+(full-rivals))/2
        b=((rivals-base)+(full-pivot))/2
        if not np.allclose(a+b,full-base,atol=1e-12,rtol=0):
            raise ValueError("Attribution does not sum to the total change")
        attrib[origin]={"pooled_mean":(100*a.mean(0)).tolist(),"relative_rivals":(100*b.mean(0)).tolist()}
    extras={}
    for a,b in (("subjects_pivot","subjects_plane"),("subjects_pivot","subjects_top2"),
                ("subjects_pivot","subjects_all"),("public_pivot","public_all"),("self_pivot","self_all")):
        extras[a+"_minus_"+b]=pair_contrast(data[a],data[b],labels)
    failure_parts=[json.loads(part["bad_json"].item()) for part in shards]
    archive=p/f"measurement-balance-{split}.npz"
    np.savez_compressed(archive,**data)
    out={"split":split,"seed":SEED,"queries":len(labels),"gallery":old["gallery"],"metric_rows":metrics,
         "deltas_over_semantic":diffs,"comparisons":extras,"symmetric_contributions":attrib,
         "infeasible_views":{k:sum(part[k] for part in failure_parts) for k in failure_parts[0]},
         "code_sha256":code,"decoder_sha256":sha(p/"semantic_measurement_budget.py"),
         "realize_sha256":sha(p/"semantic_contrast_sign_strength.py"),"target_code_sha256":old["code_sha256"],
         "target_archive_sha256":old["archive_sha256"],"kd_sha256":sha(p/"kd_eval.py"),"archive_sha256":sha(archive)}
    (p/f"measurement-balance-{split}.json").write_text(json.dumps(out,indent=2)+"\n")
    print(json.dumps(metrics),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split",choices=("sketchy_1","sketchy_2"))
    parser.add_argument("part",choices=("0","1","merge"))
    args=parser.parse_args()
    if args.part=="merge":
        merge(args.split)
    else:
        run_part(args.split,int(args.part))
