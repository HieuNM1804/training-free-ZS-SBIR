"""Measure label information in the question index separately from information in its answer."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import normalize

from gain_budget import replay,sha
from geometry import p,read
from semantic_measurement_budget import SEED,ContrastSpace,as_unit,pair_contrast
from semantic_measurement_target import gallery_halves
from semantic_rival_question import SHARDS,EDGES,answer,configure


def replay_args(k):
    levels=torch.linspace(.75,-.75,k)
    return torch.tensor([[1.,0.]]),torch.stack((levels,(1-levels.square()).sqrt()),dim=1)


def optimum(rows):
    ap=rows[:,:,0]
    return np.where(ap==ap.max(1,keepdims=True),rows[:,:,1],-np.inf).argmax(1)


@torch.inference_mode()
def score(split,part):
    configure()
    meta=torch.load(p/f"gain-budget-{split}.pt",weights_only=True,map_location="cpu")
    y,gl=meta["query_labels"],meta["gallery_labels"]
    qi,gi=meta["query_ids"].numpy(),meta["gallery_ids"].numpy()
    own=meta["source_ids_in_gallery"].numpy()
    subjects=np.unique(own)
    held=np.setdiff1d(np.arange(len(gi)),subjects)
    with np.load(p/f"rival-question-{split}.npz",allow_pickle=False) as previous:
        expected,expected_h,selectors=previous["native"],previous["native_disjoint"],previous["selected"]
    with np.load(p/f"rival-question-design-{split}.npz",allow_pickle=False) as plan:
        names=plan["word_ids"]
    fold=gallery_halves(gi)
    fold_of_query=fold[own]
    folds=[subjects[fold[subjects]==i] for i in (0,1)]
    source_pos=np.full(len(gi),-1,dtype=np.int64)
    for sub in folds:
        source_pos[sub]=np.arange(len(sub))
    if np.any(source_pos[own]<0) or np.intersect1d(subjects,held).size:
        raise ValueError("The reference and evaluation galleries overlap or a source is missing")
    _,ip,_=read("photo")
    _,qs,fs=read("sketch")
    rgb,sketches,flips=ip[gi],qs[qi],fs[qi]
    unit_image=normalize(rgb.double(),dim=1)
    means=torch.stack([torch.stack([unit_image[other[gl.numpy()[other]==c]].mean(0) for c in range(int(gl.max())+1)])
                       for other in reversed(folds)])
    drawing,photo=[torch.load(p/f"{name}.pt",weights_only=True).cuda() for name in ("drawing","photo")]
    clip=torch.jit.load("/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt",map_location="cuda").eval()
    tau=float(clip.logit_scale.exp())
    del clip
    bank=(tau*(rgb@photo.T)).softmax(1)
    mat,mat_h=bank.T.contiguous(),bank[held].T.contiguous()
    mats=[bank[ss].T.contiguous() for ss in folds]
    def cutoff(n):
        return min(200,n) if split=="sketchy_2" else n
    k,k_h=cutoff(len(gi)),cutoff(len(held))
    kr=[cutoff(len(a)-1) for a in folds]
    v,feat=replay_args(k)
    _,feat_h=replay_args(k_h)
    fr=[replay_args(n)[1] for n in kr]
    blocks=np.array_split(np.arange((len(qi)+191)//192),SHARDS[split])[part]
    record={key:[] for key in ("query_ids","native","native_disjoint","source_native","source_target")}
    edgel,edger=EDGES.cuda()
    for batch in blocks:
        ids=np.arange(192*batch,min(192*(batch+1),len(qi)))
        sl=slice(ids[0],ids[-1]+1)
        x,nx=as_unit(sketches[sl])
        f,nf=as_unit(flips[sl])
        space=ContrastSpace(torch.as_tensor(names[sl],device="cuda"),drawing,photo)
        views,lengths=(x,f),(nx,nf)
        old=tuple(space.design.mT@q.unsqueeze(-1) for q in views)
        answer_from_sketch=(x+f)/2
        target=means[fold_of_query[sl],y[sl].numpy()]
        chunks={k:[] for k in ("native","native_disjoint","source_native","source_target")}
        def reference_scores(prob):
            result=np.empty((len(ids),2))
            for j in (0,1):
                mask=np.flatnonzero(fold_of_query[sl]==j)
                if not len(mask):
                    continue
                these=ids[mask]
                scores=prob[mask]@mats[j]
                pos=torch.as_tensor(source_pos[own[these]],device="cuda")
                scores[torch.arange(len(these),device="cuda"),pos]=-torch.inf
                orders=scores.topk(kr[j],dim=1).indices
                if (orders==pos[:,None]).any():
                    raise ValueError("The selector evaluated the sketch's own source")
                result[mask]=replay(orders,y[these],gl[folds[j]],split,v,fr[j]).numpy()
            return result
        for left,right in zip(edgel,edger,strict=True):
            native,_=answer(space,old,views,lengths,answer_from_sketch,left,right,drawing,tau)
            proxy,_=answer(space,old,views,lengths,target,left,right,drawing,tau)
            native_all=replay((native@mat).topk(k,dim=1).indices,y[sl],gl,split,v,feat).numpy()
            native_held=replay((native@mat_h).topk(k_h,dim=1).indices,y[sl],gl[held],split,v,feat_h).numpy()
            chunks["native"].append(native_all)
            chunks["native_disjoint"].append(native_held)
            chunks["source_native"].append(reference_scores(native))
            chunks["source_target"].append(reference_scores(proxy))
        tall={key:np.stack(val,axis=1) for key,val in chunks.items()}
        for i in range(selectors.shape[1]):
            rr=np.arange(len(ids));decide=selectors[sl,i]
            if not np.array_equal(tall["native"][rr,decide],expected[sl,i]) or not np.array_equal(tall["native_disjoint"][rr,decide],expected_h[sl,i]):
                raise ValueError("A native answer disagrees with the original on a selected question")
        for key,matrix in tall.items():
            record[key].append(matrix)
        record["query_ids"].append(ids)
    dest=p/f"rival-selection-{split}-part{part}.npz"
    np.savez_compressed(dest,code_sha=np.array(sha(Path(__file__))),**{k:np.concatenate(v) for k,v in record.items()})
    print(json.dumps({"rows":sum(map(len,record["query_ids"])),"sha":sha(dest)}),flush=True)


def merge(split):
    pieces=[np.load(p/f"rival-selection-{split}-part{i}.npz",allow_pickle=False) for i in range(SHARDS[split])]
    code=sha(Path(__file__))
    if any(part["code_sha"].item()!=code for part in pieces):
        raise ValueError("Code mix between partitions")
    data={k:np.concatenate([part[k] for part in pieces]) for k in pieces[0].files if k!="code_sha"}
    parent=p/f"rival-question-{split}.npz"
    with np.load(parent,allow_pickle=False) as prev:
        target,target_held=prev["true_answers"],prev["true_answers_disjoint"]
        raw,raw_held=prev["semantic"],prev["semantic_disjoint"]
        labels=prev["labels"]
        if not np.array_equal(data["query_ids"],prev["query_ids"]):
            raise ValueError("Missing benchmark queries")
    rows=np.arange(len(labels))
    scores={}
    comparisons={}
    selections={}
    for scope,high,low,base in (("same_gallery",target,data["native"],raw),
                                ("unseen_photos",target_held,data["native_disjoint"],raw_held)):
        if scope=="same_gallery":
            hi_idx,lo_idx=optimum(high),optimum(low)
        else:
            hi_idx,lo_idx=optimum(data["source_target"]),optimum(data["source_native"])
        selections[scope+"_target"]=hi_idx
        selections[scope+"_native"]=lo_idx
        cases={"semantic":base,"target_index_target_answer":high[rows,hi_idx],"target_index_native_answer":low[rows,hi_idx],
               "native_index_target_answer":high[rows,lo_idx],"native_index_native_answer":low[rows,lo_idx]}
        scores[scope]={k:(100*v.mean(0)).tolist() for k,v in cases.items()}
        diffs={k:pair_contrast(v,base,labels) for k,v in cases.items() if k!="semantic"}
        for key in ("target","native"):
            diffs[key+"_index_change_only_answer"]=pair_contrast(cases[key+"_index_target_answer"],cases[key+"_index_native_answer"],labels)
        comparisons[scope]=diffs
    result=p/f"rival-selection-{split}.npz"
    np.savez_compressed(result,**data,labels=labels,**selections)
    out={"split":split,"seed":SEED,"queries":len(labels),"scores":scores,"comparisons":comparisons,
         "different_answer_sources_choose_same_pair_percent":{s:float(100*(selections[s+"_target"]==selections[s+"_native"]).mean()) for s in scores},
         "selection_independence":"Each query chooses one pair on source photos of other subjects, opposite to all target-answer donors. The second evaluation scores all photos with no human drawing, disjoint from both groups.",
         "code_sha256":code,"answer_code_sha256":sha(p/"semantic_rival_question.py"),"archive_sha256":sha(result),
         "kd_sha256":sha(p/"kd_eval.py"),"parent_sha256":sha(parent)}
    (p/f"rival-selection-{split}.json").write_text(json.dumps(out,indent=2)+"\n")
    print(json.dumps(scores),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split",choices=tuple(SHARDS))
    parser.add_argument("stage")
    args=parser.parse_args()
    if args.stage=="merge":
        merge(args.split)
    else:
        part=int(args.stage)
        if not 0<=part<SHARDS[args.split]:
            raise ValueError("Unknown shard ID")
        score(args.split,part)
