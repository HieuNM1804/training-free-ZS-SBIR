"""Value of one adaptively chosen real-valued question among the seven rival public names."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import normalize

from gain_budget import replay, sha
from geometry import p, read
from semantic_contrast_sign_strength import realize
from semantic_measurement_budget import SEED, ContrastSpace, as_unit, pair_contrast
from semantic_measurement_target import gallery_halves


EDGES = torch.triu_indices(7,7,offset=1)
SHARDS = {"sketchy_1":8, "sketchy_2":4}
POLICIES = ("exclude_names","include_names","random")


def configure():
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)


def entropy(x):
    return -(torch.xlogy(x,x) + torch.xlogy(1-x,1-x)) / np.log(2.)


def mutual_information(prob, present):
    known=present.sum(dim=-1)
    weight=present/known.clamp_min(1)[:,:,None].double()
    avg=(prob*weight).sum(-1).clamp(0,1)
    information=entropy(avg)-(entropy(prob)*weight).sum(-1)
    return torch.where(known>=2,information.clamp_min(0.),0.)


@torch.inference_mode()
def prepare(split):
    configure()
    meta=torch.load(p/f"gain-budget-{split}.pt",map_location="cpu",weights_only=True)
    with np.load(p/f"measurement-budget-{split}.npz",allow_pickle=False) as old:
        word_ids=old["word_ids"]
    words=torch.as_tensor(word_ids,device="cuda")
    l,r=EDGES.cuda()
    lhs,rhs=words[:,1+l],words[:,1+r]
    low,high=torch.minimum(lhs,rhs),torch.maximum(lhs,rhs)
    unique,inverse=torch.unique((601*low+high).flatten(),sorted=True,return_inverse=True)
    inverse=inverse.reshape(words.shape[0],-1)
    _,pictures,_=read("photo")
    images=pictures[meta["gallery_ids"].numpy()]
    text=torch.load(p/"photo.pt",weights_only=True).cuda()
    logits=images@text.T
    public=logits.argmax(1)
    count=torch.bincount(public,minlength=601)
    if int(count.max())>=16383:
        raise ValueError("The counter dtype is too small for this gallery")
    tallies=torch.empty((601,len(unique)),dtype=torch.int16,device="cuda")
    for start in range(0,len(unique),128):
        pack=unique[start:start+128]
        diff=logits[:,pack//601]-logits[:,pack%601]
        signs=(diff>0).int()*2+(diff==0).int()
        acc=torch.zeros((601,len(pack)),dtype=torch.int32,device="cuda")
        acc.index_add_(0,public,signs)
        tallies[:,start:start+len(pack)]=acc.to(torch.int16)
    scores_all=[]
    scores_excluded=[]
    eligible=[]
    for start in range(0,len(words),256):
        sl=slice(start,start+256)
        w=words[sl]
        group=w[:,None,:].expand(-1,len(l),-1)
        freq=tallies[group,inverse[sl,:,None]].double()/(2*count[group].clamp_min(1))
        present=count[group]>0
        excluded=present & (group!=lhs[sl,:,None]) & (group!=rhs[sl,:,None])
        scores_excluded.append(mutual_information(freq,excluded))
        scores_all.append(mutual_information(freq,present))
        eligible.append((excluded.sum(-1)>=2).sum(1))
    ig, ig_all = torch.cat(scores_excluded),torch.cat(scores_all)
    checks=np.random.default_rng(SEED).choice(len(words),32,replace=False)
    error=0.
    for i in checks:
        w=words[i]
        logs=logits[:,low[i]]-logits[:,high[i]]
        y=((logs>0).double()+.5*(logs==0).double())
        counts=count[w]
        empirical=torch.stack([y[public==k].mean(0) if count[k]>0 else torch.zeros(len(l),device="cuda",dtype=torch.float64) for k in w],dim=1)
        relevant=(counts>0)[None,:] & (w[None,:]!=lhs[i,:,None]) & (w[None,:]!=rhs[i,:,None])
        direct=mutual_information(empirical[None],relevant[None])[0]
        error=max(error,float((direct-ig[i]).abs().max()))
    if error>1e-10:
        raise ValueError("Computing expected information for just one sketch gives a different policy")
    def random_question(row):
        key=f"{SEED}/"+",".join(map(str,row.tolist()))
        return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8],"big")%len(l)
    selected=np.column_stack((ig.argmax(1).cpu().numpy(),ig_all.argmax(1).cpu().numpy(),
                              [random_question(row) for row in word_ids]))
    dest=p/f"rival-question-design-{split}.npz"
    np.savez_compressed(dest,selected=selected,word_ids=word_ids,ig=ig.float().cpu().numpy(),ig_all=ig_all.float().cpu().numpy(),
                        counts=count.cpu().numpy(),query_options=torch.cat(eligible).cpu().numpy(),
                        cached_word_pairs=np.array(len(unique)),independent_error=np.array(error),code_sha=np.array(sha(Path(__file__))))
    print(json.dumps({"query_rows":len(words),"word_pairs":len(unique),"sha":sha(dest)}),flush=True)


def answer(space, margins, views, lengths, photo_ref, left, right, drawing, scale):
    idx=torch.arange(len(photo_ref),device="cuda")
    diff=space.measurement[idx,right]-space.measurement[idx,left]
    value=(diff*photo_ref).sum(1)
    probabilities=[]
    bad_count=0
    for native,q,length in zip(margins,views,lengths,strict=True):
        old=native[idx,right,0]-native[idx,left,0]
        adjustment=(value-old)/2
        changed=native.clone()
        changed[idx,left,0]-=adjustment
        changed[idx,right,0]+=adjustment
        if (changed.mean(1)-native.mean(1)).abs().max().item()>1e-12 or (changed[idx,right,0]-changed[idx,left,0]-value).abs().max().item()>1e-12:
            raise ValueError("The pivot or the requested rival difference changed")
        prob,bad=realize(space,q,length,changed,drawing,scale)
        probabilities.append(prob)
        bad_count+=int(bad.sum())
    return (probabilities[0]+probabilities[1])/2,bad_count


@torch.inference_mode()
def score(split,part):
    configure()
    code=sha(Path(__file__))
    groups=SHARDS[split]
    meta=torch.load(p/f"gain-budget-{split}.pt",map_location="cpu",weights_only=True)
    with np.load(p/f"rival-question-design-{split}.npz",allow_pickle=False) as plan:
        if plan["code_sha"].item()!=code:
            raise ValueError("The precomputed policy uses different code")
        picks,names=plan["selected"],plan["word_ids"]
    with np.load(p/f"measurement-checks-{split}.npz",allow_pickle=False) as verified:
        held=verified["gallery_ids"]
        raw_other=verified["semantic"]
    y,gl=meta["query_labels"],meta["gallery_labels"]
    qi,gi=meta["query_ids"].numpy(),meta["gallery_ids"].numpy()
    own=meta["source_ids_in_gallery"].numpy()
    sources=np.unique(own)
    bits=gallery_halves(gi)
    _,all_photos,_=read("photo")
    _,all_sketch,all_flip=read("sketch")
    pictures,xs,fs=all_photos[gi],all_sketch[qi],all_flip[qi]
    as_photo=normalize(pictures.double(),dim=1)
    # This retrospective answer is fixed for a sketch and does not depend on the candidate being scored.
    mean_by_fold=torch.stack([torch.stack([as_photo[sources[(gl.numpy()[sources]==c)&(bits[sources]!=own_fold)]].mean(0)
                                 for c in range(int(gl.max())+1)]) for own_fold in (0,1)])
    if np.intersect1d(held,sources).size or len(held)+len(sources)!=len(gi):
        raise ValueError("The source-disjoint gallery includes a reference photo")
    drawing,photo=[torch.load(p/f"{n}.pt",weights_only=True).cuda() for n in ("drawing","photo")]
    clip=torch.jit.load("/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt",map_location="cuda").eval()
    scale=float(clip.logit_scale.exp())
    del clip
    q=((scale*(xs@drawing.T)).softmax(1)+(scale*(fs@drawing.T)).softmax(1))/2
    bank=(scale*(pictures@photo.T)).softmax(1)
    mat=bank.T.contiguous()
    cutoff=200 if split=="sketchy_2" else len(gl)
    k2=200 if split=="sketchy_2" else len(held)
    def features(k):
        z=torch.linspace(.75,-.75,k)
        return torch.stack((z,(1-z.square()).sqrt()),dim=1)
    vector=torch.tensor([[1.,0.]])
    feats,feats2=features(cutoff),features(k2)
    chunk_ids=np.array_split(np.arange((len(qi)+191)//192),groups)[part]
    held_matrix=bank[held].T.contiguous()
    edgel,edger=EDGES.cuda()
    full_cases,held_cases,full_native,held_native=[],[],[],[]
    measured,measured_o,rows=[],[],[]
    failures=0
    for batch in chunk_ids:
        ids=np.arange(192*batch,min(len(qi),192*(batch+1)))
        sl=slice(int(ids[0]),int(ids[-1])+1)
        x,nx=as_unit(xs[sl])
        flip,nf=as_unit(fs[sl])
        views,lengths=(x,flip),(nx,nf)
        scope=ContrastSpace(torch.as_tensor(names[sl],device="cuda"),drawing,photo)
        original=tuple(scope.design.mT @ v.unsqueeze(-1) for v in views)
        target=mean_by_fold[bits[own[sl]],y[sl].numpy()]
        native=(x+flip)/2
        def evaluate(prob):
            scores=prob@mat
            order=scores.topk(cutoff,dim=1).indices
            reduced=(prob@held_matrix).topk(k2,dim=1).indices
            a=replay(order,y[sl],gl,split,vector,feats).numpy()
            b=replay(reduced,y[sl],gl[held],split,vector,feats2).numpy()
            return a,b
        raw,raw_o=evaluate(q[sl])
        if not np.array_equal(raw,meta["original_KD"]["semantic"][sl].numpy()) or not np.array_equal(raw_o,raw_other[sl]):
            raise ValueError("Official or source-disjoint KD baseline changed")
        all_rows,other_rows=[],[]
        for left,right in zip(edgel,edger,strict=True):
            prob,bad=answer(scope,original,views,lengths,target,left,right,drawing,scale)
            failures+=bad
            a,b=evaluate(prob)
            all_rows.append(a)
            other_rows.append(b)
        ff,hh=[],[]
        for policy in range(len(POLICIES)):
            ci=torch.as_tensor(picks[sl,policy],device="cuda")
            prob,bad=answer(scope,original,views,lengths,native,edgel[ci],edger[ci],drawing,scale)
            failures+=bad
            a,b=evaluate(prob)
            ff.append(a)
            hh.append(b)
        full_cases.append(np.stack(all_rows,axis=1))
        held_cases.append(np.stack(other_rows,axis=1))
        full_native.append(np.stack(ff,axis=1))
        held_native.append(np.stack(hh,axis=1))
        measured.append(raw)
        measured_o.append(raw_o)
        rows.append(ids)
    dest=p/f"rival-question-{split}-part{part}.npz"
    np.savez_compressed(dest,query_ids=np.concatenate(rows),semantic=np.concatenate(measured),semantic_disjoint=np.concatenate(measured_o),
                        true_answers=np.concatenate(full_cases),true_answers_disjoint=np.concatenate(held_cases),
                        native=np.concatenate(full_native),native_disjoint=np.concatenate(held_native),
                        infeasible=np.array(failures),code_sha=np.array(code))
    print(json.dumps({"n":sum(len(row) for row in rows),"sha":sha(dest)}),flush=True)


def merge(split):
    shards=[np.load(p/f"rival-question-{split}-part{i}.npz",allow_pickle=False) for i in range(SHARDS[split])]
    code=sha(Path(__file__))
    if any(v["code_sha"].item()!=code for v in shards):
        raise ValueError("Mixed revisions")
    data={key:np.concatenate([v[key] for v in shards]) for key in shards[0].files if key not in ("code_sha","infeasible")}
    if not np.array_equal(data["query_ids"],np.arange(len(data["semantic"]))):
        raise ValueError("Query order differs from the official split")
    meta=torch.load(p/f"gain-budget-{split}.pt",map_location="cpu",weights_only=True)
    labels=meta["query_labels"].numpy()
    design=p/f"rival-question-design-{split}.npz"
    plan=np.load(design,allow_pickle=False)
    picks=plan["selected"]
    if len(labels)!=len(picks) or plan["code_sha"].item()!=code:
        raise ValueError("Query-independent policy mismatch")
    row=np.arange(len(labels));results={}
    for suffix in ("","_disjoint"):
        raw,truth,native=[data[n+suffix] for n in ("semantic","true_answers","native")]
        arms={"semantic":raw}
        for i,name in enumerate(POLICIES):
            arms["true_"+name]=truth[row,picks[:,i]]
            arms["native_"+name]=native[:,i]
        for keep in (False,True):
            arr=np.concatenate((raw[:,None],truth),axis=1) if keep else truth
            ap=arr[:,:,0]
            selected=np.where(ap==ap.max(1,keepdims=True),arr[:,:,1],-np.inf).argmax(1)
            arms["oracle_keep" if keep else "oracle_forced"]=arr[row,selected]
        means={k:(100*v.mean(0)).tolist() for k,v in arms.items()}
        deltas={k:pair_contrast(v,raw,labels) for k,v in arms.items() if k!="semantic"}
        vsrandom=pair_contrast(arms["true_exclude_names"],arms["true_random"],labels)
        results["full" if not suffix else "source_disjoint"]={"metrics":means,"deltas_over_semantic":deltas,"information_minus_random":vsrandom}
    saved=p/f"rival-question-{split}.npz"
    np.savez_compressed(saved,**data,labels=labels,selected=picks,edges=EDGES.numpy())
    out={"split":split,"seed":SEED,"queries":len(labels),"gallery":len(meta["gallery_ids"]),
         "source_disjoint_gallery":len(meta["gallery_ids"])-len(np.unique(meta["source_ids_in_gallery"].numpy())),
         "evaluation":results,"infeasible_view_decodes":int(sum(int(v["infeasible"]) for v in shards)),
         "number_precomputed_word_pairs":int(plan["cached_word_pairs"]),"max_single_query_computation_error":float(plan["independent_error"]),
         "no_eligible_comparisons_percent":float(100*(plan["query_options"]==0).mean()),
         "median_best_information_bits":float(np.median(plan["ig"][row,picks[:,0]])),
         "median_random_information_bits":float(np.median(plan["ig"][row,picks[:,2]])),
         "archive_sha256":sha(saved),"design_sha256":sha(design),"code_sha256":code,"kd_sha256":sha(p/"kd_eval.py"),
         "decoder_sha256":sha(p/"semantic_measurement_budget.py"),"realize_sha256":sha(p/"semantic_contrast_sign_strength.py")}
    (p/f"rival-question-{split}.json").write_text(json.dumps(out,indent=2)+"\n")
    print(json.dumps(results["full"]["metrics"]),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split",choices=tuple(SHARDS))
    parser.add_argument("stage")
    args=parser.parse_args()
    if args.stage=="prepare":
        prepare(args.split)
    elif args.stage=="merge":
        merge(args.split)
    else:
        idx=int(args.stage)
        if not 0<=idx<SHARDS[args.split]:
            raise ValueError("Unknown shard")
        score(args.split,idx)
