"""Metric capacity of a single two-word decision on the full independent semantic gallery."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from gain_budget import replay, sha
from geometry import p, read


@torch.inference_mode()
def main(split,part):
    torch.manual_seed(42)
    torch.set_num_threads(1)
    names=json.loads((p/"classes.json").read_bytes())[split]
    base=torch.load(p/f"gain-budget-{split}.pt",weights_only=True)
    gi,qi=base["gallery_ids"].tolist(),base["query_ids"].tolist()
    qt,gt=base["query_labels"],base["gallery_labels"]
    gn,v,_=read("photo");sn,x,f=read("sketch")
    assert [gn[i] for i in gi]==[names[j] for j in gt] and [sn[i] for i in qi]==[names[j] for j in qt]
    st,pt=[torch.load(p/f"{k}.pt",weights_only=True).cuda() for k in ("drawing","photo")]
    model=torch.jit.load("/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt",map_location="cuda").eval()
    tau=float(model.logit_scale.exp())
    del model
    orig=(tau*(x[qi]@st.T)).softmax(1)
    flipped=(tau*(f[qi]@st.T)).softmax(1)
    q=(orig+flipped)/2
    bank=(tau*(v[gi]@pt.T)).softmax(1).T.contiguous()
    k=200 if split=="sketchy_2" else len(gi)
    cos=torch.linspace(.75,-.75,k)
    features=torch.stack((cos,(1-cos.square()).sqrt()),1)
    vector=torch.tensor([[1.,0.]])
    pivot=(len(qi)//2//192)*192
    subset=np.arange(pivot) if part==0 else np.arange(pivot,len(qi))
    measured={n:[] for n in ("semantic","take_first","take_second")}
    info,word_pairs=[],[]
    for j in range(0,len(subset),192):
        ids=subset[j:j+192]
        rows=q[ids]
        two=rows.argsort(dim=1,descending=True,stable=True)[:,:2]
        aa,bb=two.T
        r=torch.arange(len(ids),device="cuda")
        mass=rows[r,aa]+rows[r,bb]
        a,b=rows.clone(),rows.clone()
        a[r,bb]=0.;a[r,aa]=mass
        b[r,aa]=0.;b[r,bb]=mass
        ma=orig[ids].gather(1,two)
        mb=flipped[ids].gather(1,two)
        info.append(torch.stack((ma[:,0]>=ma[:,1], mb[:,0]>=mb[:,1],mass),1).double().cpu().numpy())
        word_pairs.append(two.cpu().numpy())
        for name,changing in (("semantic",rows),("take_first",a),("take_second",b)):
            score=changing@bank
            ranked=score.topk(k,dim=1).indices
            measured[name].append(replay(ranked,qt[ids],gt,split,vector,features))
    rows={k:torch.cat(v).numpy() for k,v in measured.items()}
    if not np.array_equal(rows["semantic"],base["original_KD"]["semantic"][subset].numpy()):
        raise ValueError("Original evaluator returned a different baseline")
    out=p/f"binary-names-{split}-part{part}.npz"
    np.savez_compressed(out,query_ids=subset,word_pairs=np.concatenate(word_pairs),query_labels=qt[subset].numpy(),
                        views_and_mass=np.concatenate(info),**rows)
    print(f"Saved {len(subset)} queries",flush=True)


def merge(split):
    shards=[np.load(p/f"binary-names-{split}-part{k}.npz") for k in (0,1)]
    data={k:np.concatenate([part[k] for part in shards]) for k in shards[0].files}
    base,aa,bb=[data[k] for k in ("semantic","take_first","take_second")]
    names=json.loads((p/"classes.json").read_bytes())[split]
    ref=json.loads((p/f"gain-budget-{split}.json").read_bytes())
    if not np.array_equal(data["query_ids"],np.arange(ref["queries"])):
        raise ValueError("Query order incomplete")
    n=len(base);ii=np.arange(n)
    full=np.stack((aa,bb,base),1)
    def oracle(table):
        ap,prec=table[:,:,0],table[:,:,1]
        ok=ap==ap.max(1,keepdims=True)
        return np.where(ok,prec,-np.inf).argmax(1)
    best_binary=oracle(full[:,:2]);best_any=oracle(full)
    # Tie resolution for reporting precision does not affect the attainable AP.
    worst=(aa[:,0]>bb[:,0]).astype(int)
    choose=1-data["views_and_mass"][:,:2].astype(int)
    disagree=choose[:,0]!=choose[:,1]
    controls={"semantic":base,"always_first":aa,"always_second":bb,
              "original_choice":full[ii,choose[:,0]],"flipped_choice":full[ii,choose[:,1]],
              "best_of_two":full[ii,best_binary],"worst_of_two":full[ii,worst],
              "best_with_unchanged":full[ii,best_any],
              "resolve_only_disagreements":np.where(disagree[:,None],full[ii,best_any],base)}
    denominator=np.abs(aa[:,0]-bb[:,0])
    wm=denominator.mean()
    if wm<=0:raise ValueError("Two nominal answers give the same AP")
    test={}
    for name,h in (("always_first",np.zeros(n,dtype=int)),("original_choice",choose[:,0]),("flipped_choice",choose[:,1])):
        weighted=np.sum((h==best_binary)*denominator)/denominator.sum()
        recovered=controls["worst_of_two"][:,0].mean()+wm*weighted
        if abs(recovered-controls[name][:,0].mean())>1e-10:
            raise ValueError("Weighted-accuracy identity failed")
        test[name]=float(weighted)
    upper=controls["best_of_two"][:,0].mean()
    low=controls["worst_of_two"][:,0].mean()
    assert abs(upper-low-wm)<1e-10
    by_class={}
    for c,cls in enumerate(names):
        mask=data["query_labels"]==c
        by_class[cls]={k:(100*v[mask].mean(0)).tolist() for k,v in controls.items()}
    data["best_binary"]=best_binary
    data["best_any"]=best_any
    data["oracle_weight"]=denominator
    out=p/f"binary-names-{split}.npz"
    np.savez_compressed(out,**data)
    result={"split":split,"seed":42,"queries":n,"gallery":ref["gallery"],"metrics":{k:(100*v.mean(0)).tolist() for k,v in controls.items()},
            "by_class":by_class,"weighted_accuracy":test,"required_weighted_accuracy":{str(d):float((base[:,0].mean()+d/100-low)/wm) for d in (4,5)},
            "median_top2_mass":float(np.median(data["views_and_mass"][:,2])),"views_disagree":int(disagree.sum()),
            "fraction_ap_ties":float((denominator==0).mean()),"code_sha256":sha(Path(__file__)),
            "kd_sha256":sha(p/"kd_eval.py"),"archive_sha256":sha(out)}
    (p/f"binary-names-{split}.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps({"global":result["metrics"],"required":result["required_weighted_accuracy"]}),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split",choices=("sketchy_1","sketchy_2"))
    parser.add_argument("mode",choices=("0","1","merge"))
    args=parser.parse_args()
    if args.mode=="merge":merge(args.split)
    else:main(args.split,int(args.mode))
