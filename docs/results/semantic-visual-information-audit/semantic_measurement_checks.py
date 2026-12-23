"""Control for access to benchmark source photos and verify finite headroom for reference selection."""

import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn.functional import normalize

from gain_budget import replay, sha
from geometry import p, read
from semantic_measurement_budget import SEED, ContrastSpace, as_unit, measured_query, pair_contrast


@torch.inference_mode()
def main(split):
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.set_num_threads(1)
    privileged=np.load(p/f"measurement-budget-{split}.npz",allow_pickle=False)
    independent=np.load(p/f"measurement-unlabeled-{split}.npz",allow_pickle=False)
    if not np.array_equal(privileged["query_ids"],independent["query_ids"]):
        raise ValueError("Different query populations")
    raw=independent["semantic"]
    variants=np.stack([independent[n] for n in ("semantic","word_text","word_photo","query_photo")],axis=1)
    best=variants[:,:,0].max(axis=1)
    can_choose=variants[:,:,0]==best[:,None]
    picks=np.where(can_choose,variants[:,:,1],-np.inf).argmax(axis=1)
    oracle=variants[np.arange(len(picks)),picks]
    ceiling=pair_contrast(oracle,raw,independent["labels"])
    # This gives each query the better AP and breaks ties by precision once.
    # It is a maximum over four complete rankings, not score interpolation.

    meta=torch.load(p/f"gain-budget-{split}.pt",map_location="cpu",weights_only=True)
    references=privileged["photo_reference_ids"]
    own=meta["source_ids_in_gallery"].numpy()
    held=np.ones(len(meta["gallery_ids"]),dtype=bool)
    held[np.unique(own)]=False
    if (references[:,0]!=own).any() or held[references[:,:2]].any():
        raise ValueError("A photo used as a same-class reference is in the evaluation gallery")
    gt=meta["gallery_labels"][held]
    truth=meta["query_labels"]
    if np.unique(gt).size!=np.unique(truth).size:
        raise ValueError("Missing class in the independent gallery")
    qi,gi=meta["query_ids"].tolist(),meta["gallery_ids"].tolist()
    _,all_photos,_=read("photo")
    _,all_sketches,all_flips=read("sketch")
    images,sketches,flip=all_photos[gi],all_sketches[qi],all_flips[qi]
    photo_ref=normalize(images.double(),dim=1)
    drawing,photo=[torch.load(p/f"{key}.pt",weights_only=True).cuda() for key in ("drawing","photo")]
    model=torch.jit.load("/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt",map_location="cuda").eval()
    tau=float(model.logit_scale.exp())
    del model
    semantic=((tau*(sketches @ drawing.T)).softmax(1)+(tau*(flip @ drawing.T)).softmax(1))/2
    gallery=(tau*(images @ photo.T)).softmax(1)[held].T.contiguous()
    fixed_names=privileged["word_ids"]
    k=200 if split=="sketchy_2" else len(gt)
    lin=torch.linspace(.75,-.75,k)
    feats=torch.stack((lin,(1-lin.square()).sqrt()),dim=1)
    vector=torch.tensor([[1.,0.]])
    rows={"semantic":[],"distinct_peer":[]}
    for i in range(0,len(truth),192):
        sl=slice(i,i+192)
        names=semantic[sl].argsort(dim=1,descending=True,stable=True)[:,:8]
        if not np.array_equal(names.cpu().numpy(),fixed_names[sl]):
            raise ValueError("The nominated public words changed")
        space=ContrastSpace(names,drawing,photo)
        x,nx=as_unit(sketches[sl])
        f,nf=as_unit(flip[sl])
        peer=photo_ref[references[sl,1]]
        q,_,_,_=measured_query(space,(x,f),(nx,nf),(peer,peer),drawing,tau)
        for n,prob in (("semantic",semantic[sl]),("distinct_peer",q)):
            ids=(prob @ gallery).topk(k,dim=1).indices
            rows[n].append(replay(ids,truth[sl],gt,split,vector,feats).numpy())
    data={n:np.concatenate(rr) for n,rr in rows.items()}
    archive=p/f"measurement-checks-{split}.npz"
    np.savez_compressed(archive,query_ids=privileged["query_ids"],labels=truth.numpy(),gallery_ids=np.flatnonzero(held),
                        oracle=oracle,oracle_pick=picks,**data)
    out={"split":split,"seed":SEED,"queries":len(truth),"gallery_with_no_source_photos":int(held.sum()),
         "excluded_photos":int((~held).sum()),"source_disjoint_metrics":{k:(100*v.mean(0)).tolist() for k,v in data.items()},
         "source_disjoint_paired_difference":pair_contrast(data["distinct_peer"],data["semantic"],truth.numpy()),
         "full_gallery_four_choice_ceiling":(100*oracle.mean(0)).tolist(),"full_gallery_four_choice_gain":ceiling,
         "archive_sha256":sha(archive),"code_sha256":sha(Path(__file__)),"kd_sha256":sha(p/"kd_eval.py"),
         "budget_input_sha256":sha(p/f"measurement-budget-{split}.npz"),"control_input_sha256":sha(p/f"measurement-unlabeled-{split}.npz")}
    (p/f"measurement-checks-{split}.json").write_text(json.dumps(out,indent=2)+"\n")
    print(json.dumps({k:out[k] for k in ("source_disjoint_metrics","full_gallery_four_choice_ceiling")}),flush=True)


if __name__=="__main__":
    if len(sys.argv)!=2 or sys.argv[1] not in ("sketchy_1","sketchy_2"):
        raise ValueError("An official Sketchy split is required")
    main(sys.argv[1])
