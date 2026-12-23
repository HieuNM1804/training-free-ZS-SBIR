"""Factor the query reader and the independent photo index using class names as diagnostic oracles."""

import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import torch
from tokenizers.models import BPE
from torch.nn.functional import normalize

from gain_budget import replay, sha
from geometry import p, read


def text_vectors(model, prompts):
    tokens=json.loads((p/"vocab.json").read_bytes())
    merges=[tuple(s.split()) for s in (p/"merges.txt").read_text().splitlines()[1:] if s]
    bpe=BPE(tokens,merges,end_of_word_suffix="</w>")
    ids=torch.zeros(len(prompts),77,dtype=torch.long,device="cuda")
    for i,prompt in enumerate(prompts):
        units=re.findall(r"'s|'t|'re|'ve|'m|'ll|'d|[a-z]+|[0-9]|[^\sa-z0-9]+",prompt.lower())
        seq=[tokens["<|startoftext|>"]]+[piece.id for word in units for piece in bpe.tokenize(word)]+[tokens["<|endoftext|>"]]
        if len(seq)>77:raise ValueError(prompt)
        ids[i,:len(seq)]=torch.as_tensor(seq)
    return normalize(torch.cat([model.encode_text(row).float() for row in ids.split(96)]),dim=1)


def source_prob(images,mirror,bank,tau):
    return ((tau*(images@bank.T)).softmax(1)+(tau*(mirror@bank.T)).softmax(1))/2


def contrast(x,y,labels):
    point=100*(x-y)
    cls=np.unique(labels)
    sums=np.array([point[labels==k].sum(0) for k in cls])
    count=np.array([(labels==k).sum() for k in cls])
    rng=np.random.default_rng(42)
    pick=rng.integers(len(cls),size=(10000,len(cls)))
    area=sums[pick].sum(1)/count[pick].sum(1)[:,None]
    return {"points":point.mean(0).tolist(),"ci95":np.quantile(area,[.025,.975],axis=0).tolist()}


@torch.inference_mode()
def main(split,shard):
    torch.manual_seed(42)
    torch.set_num_threads(1)
    names=json.loads((p/"classes.json").read_bytes())[split]
    named=[w.replace("_"," ") for w in names]
    vocab=json.loads((p/"words.json").read_bytes())
    public_lookup={word.casefold():i for i,word in enumerate(vocab)}
    overlap=[public_lookup.get(w.casefold(),-1) for w in named]
    cached=torch.load(p/f"gain-budget-{split}.pt",weights_only=True)
    qi,gi=cached["query_ids"].tolist(),cached["gallery_ids"].tolist()
    truth,labels=cached["query_labels"],cached["gallery_labels"]
    pn,v,_=read("photo")
    sn,x,f=read("sketch")
    if [names[j] for j in truth]!=[sn[i] for i in qi] or [names[j] for j in labels]!=[pn[i] for i in gi]:
        raise ValueError("Cache and split order differ")
    st,pt=[torch.load(p/f"{name}.pt",weights_only=True).cuda() for name in ("drawing","photo")]
    model=torch.jit.load("/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt",map_location="cuda").eval()
    tau=float(model.logit_scale.exp())
    draw=text_vectors(model,[f"a drawing of a {w}." for w in named])
    photo=text_vectors(model,[f"a photo of the {w}." for w in named])
    del model
    if torch.linalg.norm(st[0]).item()<.99:
        raise ValueError("Unexpected text bank normalization")
    source_prototype=(tau*(draw@st.T)).softmax(1)
    target_prototype=(tau*(photo@pt.T)).softmax(1)
    overlap_ix=[i for i,k in enumerate(overlap) if k>=0]
    public_ix=[overlap[i] for i in overlap_ix]
    if overlap_ix:
        cos=[(a[overlap_ix]*b[public_ix]).sum(1) for a,b in ((draw,st),(photo,pt))]
        min_cos=float(torch.cat(cos).min())
        if min_cos<.99999:raise ValueError("Exact name does not reproduce its public embedding")
    else:min_cos=None
    pword=(tau*(v[gi]@pt.T)).softmax(1)
    qword=source_prob(x[qi],f[qi],st,tau)
    pdirect=(tau*(v[gi]@photo.T)).softmax(1)
    qdirect=source_prob(x[qi],f[qi],draw,tau)
    source_overlap=qword@source_prototype.T
    target_overlap=pword@target_prototype.T
    qtext=source_overlap/source_overlap.sum(1,keepdim=True)
    ptext=target_overlap/target_overlap.sum(1,keepdim=True)
    # Multiplying a query by a constant leaves its image ranking invariant.
    k=200 if split=="sketchy_2" else len(gi)
    cos=torch.linspace(.75,-.75,k)
    feat=torch.stack((cos,(1-cos.square()).sqrt()),1)
    vector=torch.tensor([[1.,0.]])
    cut=(len(qi)//2//192)*192
    subset=np.arange(cut) if shard==0 else np.arange(cut,len(qi))
    names_arms=("semantic","direct_direct","direct_via_words","via_words_direct","via_words_both",
                "given_class_direct","given_class_via_words","given_class_public_index")
    collected={k:[] for k in names_arms}
    for i in range(0,len(subset),192):
        ids=subset[i:i+192]
        lab=truth[ids]
        batch=lab.cuda()
        scores=(qword[ids]@pword.T.contiguous(),
                qdirect[ids]@pdirect.T.contiguous(),qdirect[ids]@ptext.T.contiguous(),
                qtext[ids]@pdirect.T.contiguous(),qtext[ids]@ptext.T.contiguous(),
                pdirect.T[batch],ptext.T[batch],target_overlap.T[batch])
        for name,z in zip(names_arms,scores,strict=True):
            order=z.topk(k,dim=1).indices
            collected[name].append(replay(order,lab,labels,split,vector,feat))
    result={k:torch.cat(vv).numpy() for k,vv in collected.items()}
    if not np.array_equal(result["semantic"],cached["original_KD"]["semantic"][subset].numpy()):
        raise ValueError("Baseline KD differs per query")
    result.update(query_ids=subset,labels=truth[subset].numpy(),class_names=np.array(names),
                  class_public_indices=np.array(overlap),min_anchor_cosine=np.array(min_cos),
                  query_top1=np.stack((qdirect[subset].argmax(1).cpu(),qtext[subset].argmax(1).cpu())),
                  gallery_class_correct=np.stack(((pdirect.argmax(1).cpu()==labels).double().mean(),
                                                    (ptext.argmax(1).cpu()==labels).double().mean())))
    out=p/f"class-name-oracle-{split}-part{shard}.npz"
    np.savez_compressed(out,**result)
    print(f"{len(subset)} rows",flush=True)


def merge(split):
    parts=[np.load(p/f"class-name-oracle-{split}-part{j}.npz",allow_pickle=False) for j in range(2)]
    arms=("semantic","direct_direct","direct_via_words","via_words_direct","via_words_both",
          "given_class_direct","given_class_via_words","given_class_public_index")
    full={k:np.concatenate([part[k] for part in parts]) for k in (*arms,"query_ids","labels")}
    top=np.concatenate([part["query_top1"] for part in parts],axis=1)
    ref=json.loads((p/f"gain-budget-{split}.json").read_bytes())
    if not np.array_equal(full["query_ids"],np.arange(ref["queries"])):raise ValueError("Incomplete")
    labels=full["labels"];words=parts[0]["class_public_indices"]
    overlap=words[labels]>=0
    data={"split":split,"seed":42,"queries":len(labels),"gallery":ref["gallery"],
          "class_names":parts[0]["class_names"].tolist(),"class_overlaps":[str(n) for n,i in zip(parts[0]["class_names"],words,strict=True) if i>=0],
          "min_cosine_check":float(parts[0]["min_anchor_cosine"]),"arms":{},"paired":{},"top1_accuracy":{}}
    for name,mask in (("all",np.ones(len(labels),dtype=bool)),("exact_public_name",overlap),("other_name",~overlap)):
        if mask.sum():
            data["arms"][name]={"n":int(mask.sum()),"metrics":{k:(100*full[k][mask].mean(0)).tolist() for k in arms}}
            data["top1_accuracy"][name]={"direct":float(100*(top[0,mask]==labels[mask]).mean()),
                                         "via_words":float(100*(top[1,mask]==labels[mask]).mean())}
    for a,b in (("direct_direct","semantic"),("direct_direct","given_class_direct"),("direct_direct","via_words_direct"),
                ("direct_direct","direct_via_words"),("given_class_direct","given_class_public_index"),
                ("given_class_public_index","semantic")):
        data["paired"][f"{a}_minus_{b}"]=contrast(full[a],full[b],labels)
    if not np.array_equal(parts[0]["gallery_class_correct"],parts[1]["gallery_class_correct"]):
        raise ValueError("Different independent photo banks")
    data["photo_class_accuracy"]=list(100*parts[0]["gallery_class_correct"])
    out=p/f"class-name-oracle-{split}.npz"
    np.savez_compressed(out,**full,query_prediction=top,class_public_indices=words)
    data.update(archive_sha256=sha(out),code_sha256=sha(Path(__file__)),kd_sha256=sha(p/"kd_eval.py"))
    (p/f"class-name-oracle-{split}.json").write_text(json.dumps(data,indent=2)+"\n")
    print(json.dumps(data["arms"]["all"]),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split",choices=("sketchy_1","sketchy_2"))
    parser.add_argument("mode",choices=("0","1","merge"))
    args=parser.parse_args()
    if args.mode=="merge":merge(args.split)
    else:main(args.split,int(args.mode))
