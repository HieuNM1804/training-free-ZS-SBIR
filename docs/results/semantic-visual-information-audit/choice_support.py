"""Full-split, gallery-independent ablation of the choice-set denominator in semantic retrieval."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from class_name_oracle import contrast, source_prob
from gain_budget import replay, sha
from geometry import p, read

ARMS=("semantic","top32","support_only","conditional")


@torch.inference_mode()
def main(split,part):
    torch.manual_seed(42)
    torch.set_num_threads(1)
    names=json.loads((p/"classes.json").read_bytes())[split]
    archive=torch.load(p/f"gain-budget-{split}.pt",weights_only=True)
    gi,qi=archive["gallery_ids"].tolist(),archive["query_ids"].tolist()
    gt,qt=archive["gallery_labels"],archive["query_labels"]
    n,v,_=read("photo")
    c,x,flip=read("sketch")
    assert [n[i] for i in gi]==[names[j] for j in gt]
    assert [c[i] for i in qi]==[names[j] for j in qt]
    st,pt=[torch.load(p/f"{n}.pt",weights_only=True).cuda() for n in ("drawing","photo")]
    clip=torch.jit.load("/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt",map_location="cuda").eval()
    tau=float(clip.logit_scale.exp())
    del clip
    query=source_prob(x[qi],flip[qi],st,tau)
    bank=(tau*(v[gi]@pt.T)).softmax(1).T.contiguous()
    gl=gt.cuda()
    k=200 if split=="sketchy_2" else len(gi)
    pk=200 if split=="sketchy_2" else 100
    cosine=torch.linspace(.75,-.75,k)
    feature=torch.stack((cosine,(1-cosine.square()).sqrt()),1)
    vector=torch.tensor([[1.,0.]])
    pivot=(len(qi)//2//192)*192
    ids=np.arange(pivot) if part==0 else np.arange(pivot,len(qi))
    metric_rows={key:[] for key in ARMS}
    winners={key:[] for key in ARMS}
    masses=[]
    max_error=0.
    for j in range(0,len(ids),192):
        indices=ids[j:j+192]
        q=query[indices]
        chosen=q.argsort(dim=1,descending=True,stable=True)[:,:32]
        choose=torch.zeros_like(q).scatter_(1,chosen,1.)
        retained=q*choose
        m_q=retained.sum(1,keepdim=True)
        full=q@bank
        weighted=retained@bank
        support=choose@bank
        if (support<=0).any() or not torch.isfinite(support).all():raise ValueError("Undefined support event")
        conditional=weighted.double()/(m_q.double()*support.double())
        max_error=max(max_error,(weighted.double()-m_q.double()*support.double()*conditional).abs().max().item())
        if max_error>1e-12:raise ValueError("Non-factoring score")
        masses.append(m_q.cpu().numpy())
        for name,score in zip(ARMS,(full,weighted,support,conditional),strict=True):
            rank=score.topk(k,dim=1).indices
            y=qt[indices]
            metric_rows[name].append(replay(rank,y,gt,split,vector,feature))
            first=rank[:,0]
            winners[name].append(torch.stack((first,gl[first]==y.cuda(),support.gather(1,first[:,None]).flatten()),1).cpu().numpy())
    results={k:torch.cat(v).numpy() for k,v in metric_rows.items()}
    if not np.array_equal(results["semantic"],archive["original_KD"]["semantic"][ids].numpy()):
        raise ValueError("KD no longer reproduces Semantic Dot")
    out=p/f"choice-support-{split}-part{part}.npz"
    np.savez_compressed(out,query_indices=ids,query_labels=qt[ids].numpy(),query_mass=np.concatenate(masses),
                        **results,**{k+"_first":np.concatenate(v) for k,v in winners.items()},identity_error=max_error)
    print(f"Saved {len(ids)} queries, precision at {pk}",flush=True)


def merge(split):
    parts=[np.load(p/f"choice-support-{split}-part{j}.npz") for j in (0,1)]
    raw={k:np.concatenate([part[k] for part in parts]) for k in parts[0].files if k!="identity_error"}
    ref=json.loads((p/f"gain-budget-{split}.json").read_bytes())
    if not np.array_equal(raw["query_indices"],np.arange(ref["queries"])):raise ValueError("Missing queries")
    scores={k:(100*raw[k].mean(0)).tolist() for k in ARMS}
    base=scores["semantic"]
    if np.max(np.abs(np.array(ref["global_KD_percents"]["semantic"])-base))>1e-9:
        raise ValueError("Full metric mismatch")
    stats={}
    for k in ARMS:
        top=raw[k+"_first"];good=top[:,1].astype(bool)
        stats[k]={"top1_accuracy":float(100*good.mean()),"median_support_when_correct":float(np.median(top[good,2])),
                  "median_support_when_wrong":float(np.median(top[~good,2]))}
    diffs={}
    for a,b in (("conditional","top32"),("support_only","top32"),("top32","semantic")):
        diffs[f"{a}_minus_{b}"]=contrast(raw[a],raw[b],raw["query_labels"])
    output=p/f"choice-support-{split}.npz"
    np.savez_compressed(output,**raw)
    summary={"split":split,"seed":42,"K":32,"queries":ref["queries"],"gallery":ref["gallery"],
             "metrics":scores,"diffs":diffs,"first":stats,"median_query_mass":float(np.median(raw["query_mass"])),
             "identity_error":float(max(a["identity_error"] for a in parts)),"code_sha256":sha(Path(__file__)),
             "kd_sha256":sha(p/"kd_eval.py"),"archive_sha256":sha(output)}
    (p/f"choice-support-{split}.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(scores),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split",choices=("sketchy_1","sketchy_2"))
    parser.add_argument("mode",choices=("0","1","merge"))
    args=parser.parse_args()
    if args.mode=="merge":merge(args.split)
    else:main(args.split,int(args.mode))
