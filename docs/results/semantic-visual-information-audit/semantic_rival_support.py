"""Label-free rival-only controls and the best simultaneous support of public words on real photos."""

import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn.functional import normalize

from gain_budget import replay,sha
from geometry import p,read
from semantic_measurement_balance import components
from semantic_measurement_budget import SEED,ContrastSpace,as_unit,pair_contrast
from semantic_measurement_target import GroupTable,gallery_halves


def support_bounds(rank,prob,words,halves):
    rank_values=[]
    floors=[]
    for block in words.split(32):
        r=rank[block]
        pword=prob[block]
        ranks_here=[]
        p_here=[]
        for k in (2,4,7):
            worst=r[:,:k].amax(1)
            floor=pword[:,:k].amin(1)
            ranks_here.append(torch.stack([worst[:,col].amin(1) for col in halves],1))
            p_here.append(torch.stack([floor[:,col].amax(1) for col in halves],1))
        rank_values.append(torch.stack(ranks_here,1).cpu().numpy())
        floors.append(torch.stack(p_here,1).cpu().numpy())
    return np.concatenate(rank_values),np.concatenate(floors)


@torch.inference_mode()
def main(split):
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    meta=torch.load(p/f"gain-budget-{split}.pt",map_location="cpu",weights_only=True)
    with np.load(p/f"measurement-target-{split}.npz",allow_pickle=False) as prev:
        baseline_kd,full_native,public_all=prev["semantic"],prev["native"],prev["public_first"]
    with np.load(p/f"measurement-budget-{split}.npz",allow_pickle=False) as prev:
        names=prev["word_ids"]
    qi,gi=meta["query_ids"].numpy(),meta["gallery_ids"].numpy()
    y,gl=meta["query_labels"],meta["gallery_labels"]
    _,im,_=read("photo")
    _,xbank,fbank=read("sketch")
    im,xbank,fbank=im[gi],xbank[qi],fbank[qi]
    drawing,photo=[torch.load(p/f"{n}.pt",weights_only=True).cuda() for n in ("drawing","photo")]
    clip=torch.jit.load("/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt",map_location="cuda").eval()
    scale=float(clip.logit_scale.exp())
    del clip
    q=((scale*(xbank@drawing.T)).softmax(1)+(scale*(fbank@drawing.T)).softmax(1))/2
    gallery=(scale*(im@photo.T)).softmax(1)
    pose=gallery.argmax(1).cpu()
    fold=gallery_halves(gi)
    columns=[torch.as_tensor(np.flatnonzero(fold==h),device="cuda") for h in (0,1)]
    full_matrix=gallery.T.contiguous()
    half_matrices=[gallery[col].T.contiguous() for col in columns]
    vectors=normalize(im.double(),dim=1).cpu()
    groups=[GroupTable(vectors,pose,fold!=h,601) for h in (0,1)]
    ranked=gallery.argsort(dim=1,descending=True,stable=True)
    rk=torch.empty_like(ranked,dtype=torch.int16)
    levels=torch.arange(1,602,device="cuda",dtype=torch.int16)[None,:].expand_as(rk)
    rk.scatter_(1,ranked,levels)
    word_ids=torch.as_tensor(names,device="cuda")
    bounds,floors=support_bounds(rk.T.contiguous(),full_matrix,word_ids[:,1:],columns)
    cutoff=200 if split=="sketchy_2" else len(gl)
    levels=torch.linspace(.75,-.75,cutoff)
    feats=torch.stack((levels,(1-levels.square()).sqrt()),dim=1)
    vector=torch.tensor([[1.,0.]])
    results={}
    failures=0
    for i in range(0,len(qi),192):
        sl=slice(i,i+192)
        words=word_ids[sl]
        x,nx=as_unit(xbank[sl])
        f,nf=as_unit(fbank[sl])
        v,n=(x,f),(nx,nf)
        space=ContrastSpace(words,drawing,photo)
        raw=q[sl]@full_matrix
        sketch,bad=components(space,v,n,v,("rivals","all"),drawing,scale)
        failures+=sum(bad.values())
        scores={"semantic":raw,"self_rivals":sketch["rivals"]@full_matrix,"self_all":sketch["all"]@full_matrix,
                "public_rivals":torch.empty_like(raw),"public_all":torch.empty_like(raw)}
        for h,col in enumerate(columns):
            first=words[:,0]
            reference=groups[h].means[first]
            valid=groups[h].counts[first]>0
            pp,bad=components(space,v,n,(reference,reference),("rivals","all"),drawing,scale)
            failures+=sum(bad.values())
            for key,value in pp.items():
                scores["public_"+key][:,col]=torch.where(valid[:,None],value@half_matrices[h],raw[:,col])
        for key,matrix in scores.items():
            order=matrix.topk(cutoff,dim=1).indices
            kd=replay(order,y[sl],gl,split,vector,feats).numpy()
            results.setdefault(key,[]).append(kd)
        for key,known in (("semantic",baseline_kd),("self_all",full_native),("public_all",public_all)):
            if not np.array_equal(results[key][-1],known[sl]):
                raise ValueError("Control differs from archived score for "+key)
    rows={k:np.concatenate(v) for k,v in results.items()}
    summary={}
    for j,k in enumerate((2,4,7)):
        full=bounds[:,j].min(1)
        both=bounds[:,j].max(1)
        pr=floors[:,j].max(1)
        summary[str(k)]={"best_worst_rank_p10_p50_p90":np.quantile(full,[.1,.5,.9]).tolist(),
                         "independent_halves_worse_best_rank_p10_p50_p90":np.quantile(both,[.1,.5,.9]).tolist(),
                         "best_worst_probability_p10_p50_p90":np.quantile(pr,[.1,.5,.9]).tolist(),
                         "all_names_in_top_32_any_photo_percent":float(100*(full<=32).mean()),
                         "all_names_in_top_32_separate_photos_both_halves_percent":float(100*(both<=32).mean())}
    dest=p/f"rival-support-{split}.npz"
    np.savez_compressed(dest,query_ids=np.arange(len(qi)),labels=y.numpy(),word_ids=names,best_worst_rank=bounds,
                        max_min_probability=floors,**rows)
    report={"split":split,"seed":SEED,"queries":len(qi),"gallery":len(gi),"bounds_by_word_count":summary,
            "metric_rows":{k:(100*v.mean(0)).tolist() for k,v in rows.items()},
            "deltas":{k:pair_contrast(rows[k],baseline_kd,y.numpy()) for k in ("self_rivals","public_rivals")},
            "infeasible_views":failures,"archive_sha256":sha(dest),"code_sha256":sha(Path(__file__)),
            "kd_sha256":sha(p/"kd_eval.py"),"parent_targets_sha256":sha(p/f"measurement-target-{split}.npz"),
            "component_code_sha256":sha(p/"semantic_measurement_balance.py")}
    (p/f"rival-support-{split}.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({"scores":report["metric_rows"],"bounds":summary}),flush=True)


if __name__=="__main__":
    if len(sys.argv)!=2 or sys.argv[1] not in ("sketchy_1","sketchy_2"):
        raise ValueError("An official Sketchy split is required")
    main(sys.argv[1])
