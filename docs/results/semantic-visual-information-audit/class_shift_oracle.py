"""Replay KD-SBIR on full gallery and isolate information supplied by each class oracle."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from gain_budget import all_paths, replay, sha
from geometry import p, read

ARMS=("semantic","outside_both","target_class_only","source_class_only","both_class","class_photo_no_sketch")


def calibration(truth, source, inv, number, rgb, draw, mirror, name_paths, labels):
    nclass = int(truth.max())+1
    device=rgb.device
    avg=torch.zeros((len(source),draw.shape[1]),dtype=torch.float64,device=device)
    avg.index_add_(0,inv,(draw.double()+mirror.double())/2)
    avg/=number[:,None]
    label=labels[source].cpu().numpy()
    ids=source.cpu().tolist()
    fold=np.empty(len(ids),dtype=np.int64)
    for c in range(nclass):
        def order(j):
            name=Path(name_paths[ids[j]])
            return hashlib.sha256(f"42/{name.parent.name}/{name.stem}".encode()).digest()
        cs=sorted(np.flatnonzero(label==c).tolist(),key=order)
        fold[cs[::2]],fold[cs[1::2]]=0,1
    fold=torch.as_tensor(fold,device=device)
    class_label=labels[source]
    rgb_bank=rgb[source].double()
    result=[]
    for f in (0,1):
        per_p,per_s=[],[]
        for c in range(nclass):
            keep=(fold==f)&(class_label==c)
            if int(keep.sum())<2: raise ValueError("Insufficient source objects in calibration")
            per_p.append(rgb_bank[keep].mean(0))
            per_s.append(avg[keep].mean(0))
        mu_p,mu_s=torch.stack(per_p),torch.stack(per_s)
        result.append(torch.stack((mu_p,mu_s,(mu_p.sum(0)-mu_p)/(nclass-1),(mu_s.sum(0)-mu_s)/(nclass-1)),1))
    return torch.stack(result).float(),fold[inv]


@torch.inference_mode()
def main(split,part):
    torch.manual_seed(42)
    torch.set_num_threads(1)
    cls=json.loads((p/"classes.json").read_bytes())[split]
    old=torch.load(p/f"gain-budget-{split}.pt",weights_only=True)
    gi,qi=old["gallery_ids"].tolist(),old["query_ids"].tolist()
    own,truth,labels=[old[k].cuda() for k in ("source_ids_in_gallery","query_labels","gallery_labels")]
    yn,v,_=read("photo")
    sn,x,f=read("sketch")
    if [yn[i] for i in gi]!=[cls[j] for j in labels.tolist()] or [sn[i] for i in qi]!=[cls[j] for j in truth.tolist()]:
        raise ValueError("The reference order changed")
    names=all_paths("photo")
    photo_paths=[names[i] for i in gi]
    st=torch.load(p/"drawing.pt",weights_only=True).cuda()
    pt=torch.load(p/"photo.pt",weights_only=True).cuda()
    model=torch.jit.load("/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt",map_location="cuda").eval()
    tau=float(model.logit_scale.exp())
    del model
    raw_q,mirror=x[qi]@st.T,f[qi]@st.T
    rgb=v[gi]@pt.T
    source,inv,number=own.unique(sorted=True,return_inverse=True,return_counts=True)
    means,fold=calibration(truth,source,inv,number,rgb,raw_q,mirror,photo_paths,labels)
    bank=(tau*rgb).softmax(1).T.contiguous()
    pivot=((len(qi)//2)//192)*192
    query_indices=(np.arange(pivot) if part==0 else np.arange(pivot,len(qi)))
    k=200 if split=="sketchy_2" else len(gi)
    levels=torch.linspace(.75,-.75,k)
    feats=torch.stack((levels,(1-levels.square()).sqrt()),dim=1)
    vector=torch.tensor([[1.,0.]])
    qt,gt=truth.cpu(),labels.cpu()
    scores={key:[] for key in ARMS}
    for at in range(0,len(query_indices),192):
        ix=torch.as_tensor(query_indices[at:at+192],device="cuda")
        cp,cs,p_out,s_out=means[1-fold[ix],truth[ix]].unbind(1)
        q,flipped=raw_q[ix],mirror[ix]
        def posterior(shift):
            return ((tau*(q+shift)).softmax(1)+(tau*(flipped+shift)).softmax(1))/2
        probs=(posterior(0.),posterior(p_out-s_out),posterior(cp-s_out),posterior(p_out-cs),posterior(cp-cs),(tau*cp).softmax(1))
        for name,prob in zip(ARMS,probs,strict=True):
            order=(prob@bank).topk(k,dim=1).indices
            scores[name].append(replay(order,qt[ix.cpu()],gt,split,vector,feats))
    results={k:torch.cat(v).numpy() for k,v in scores.items()}
    reference=old["original_KD"]["semantic"][query_indices].numpy()
    error=np.abs(reference-results["semantic"])
    out=p/f"class-shift-oracle-{split}-part{part}.npz"
    np.savez_compressed(out,query_ids=query_indices,source_ids=own[query_indices].cpu().numpy(),
                        labels=qt[query_indices].numpy(),calibration_fold=(1-fold[query_indices]).cpu().numpy(),
                        reference_baseline=reference,**results)
    print(json.dumps({"rows":len(query_indices),"max_per_query_raw_error":error.max().item()}),flush=True)


def merge(split):
    parts=[np.load(p/f"class-shift-oracle-{split}-part{j}.npz") for j in range(2)]
    result={k:np.concatenate([f[k] for f in parts]) for k in parts[0].files}
    ref=json.loads((p/f"gain-budget-{split}.json").read_bytes())
    n=ref["queries"]
    if not np.array_equal(result["query_ids"],np.arange(n)):
        raise ValueError("The oracle missed full unseen queries")
    metrics={k:(100*result[k].mean(0)).tolist() for k in ARMS}
    baseline_error=np.max(np.abs(result["semantic"]-result["reference_baseline"]))
    if baseline_error>2e-6:
        raise ValueError(f"Per-query baseline failed replay: {baseline_error}")
    if np.max(np.abs(np.array(metrics["semantic"])-ref["global_KD_percents"]["semantic"]))>1e-5:
        raise ValueError("The reference full split is not reproduced")
    # The mean over queries is the exact KD metric. For the paired interval resample whole classes.
    labels=result["labels"]
    classes=np.unique(labels)
    rng=np.random.default_rng(42)
    boot=rng.integers(len(classes),size=(10000,len(classes)))
    sums={k:np.array([result[k][labels==c].sum(0) for c in classes]) for k in ARMS}
    ns=np.array([(labels==c).sum() for c in classes])
    comparisons={}
    for a,b in (("both_class","semantic"),("target_class_only","semantic"),("source_class_only","semantic"),
                ("both_class","target_class_only"),("both_class","class_photo_no_sketch"),("both_class","outside_both")):
        block=100*(sums[a]-sums[b])
        delta=block[boot].sum(1)/ns[boot].sum(1)[:,None]
        comparisons[f"{a}_minus_{b}"]={"points":(block.sum(0)/n).tolist(),
                                        "ci95":np.quantile(delta,[.025,.975],axis=0).tolist()}
    archive=p/f"class-shift-oracle-{split}.npz"
    np.savez_compressed(archive,**result)
    summary={"split":split,"seed":42,"queries":n,"gallery":ref["gallery"],"metrics":metrics,
             "paired_differences":comparisons,"baseline_max_per_query_error":float(baseline_error),
             "source_objects":len(np.unique(result["source_ids"])),"code_sha256":sha(Path(__file__)),
             "kd_sha256":sha(p/"kd_eval.py"),"archive_sha256":sha(archive)}
    (p/f"class-shift-oracle-{split}.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(metrics),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split",choices=("sketchy_1","sketchy_2"))
    parser.add_argument("mode",choices=("0","1","merge"))
    args=parser.parse_args()
    if args.mode=="merge":merge(args.split)
    else:main(args.split,int(args.mode))
