"""Build word-pair codes from disjoint image evidence and evaluate every unseen sketch with the KD evaluator."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from cross_view_lexical_evidence import block_table, condition_on_reports, discretize, fit_code, kl_terms, paired_and_independent
from gain_budget import replay, sha
from geometry import p,read
from semantic_measurement_budget import pair_contrast
from semantic_measurement_target import gallery_halves


CHECKPOINT = "/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt"
SEED = 42
SHARDS = {"sketchy_1":6,"sketchy_2":2}
SIZES = (16,32,64)


def setup():
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.set_num_threads(1)


def word_halves():
    permutation=np.random.default_rng(SEED).permutation(601)
    return np.sort(permutation[:300]),np.sort(permutation[300:])


def reports(image,views,draw,photo,tau):
    left=[(tau*(v@draw.T)).softmax(1) for v in views.unbind(1)]
    right=[(tau*(v@photo.T)).softmax(1) for v in views.unbind(1)]
    return left,right,(tau*(image@draw.T)).softmax(1),(tau*(image@photo.T)).softmax(1)


def measured_laws(records,idx):
    a,b,whole_a,whole_b=records
    left=[v[idx] for v in a]
    right=[v[idx] for v in b]
    perm=np.random.default_rng(SEED).permutation(len(idx))
    different=paired_and_independent(left,[right[1],right[0]])
    same=paired_and_independent(left,right)
    whole=paired_and_independent([whole_a[idx]],[whole_b[idx]])
    broken=paired_and_independent(left,[right[1][perm],right[0][perm]])
    return {"complement":different,"same_patch":same,"whole":whole,"shuffled":broken}


@torch.inference_mode()
def fit(split,held):
    setup()
    meta=torch.load(p/f"gain-budget-{split}.pt",weights_only=True,map_location="cpu")
    gi=meta["gallery_ids"].numpy()
    all_parts=[torch.load(p/f"lexical-views-{i}.pt",map_location="cpu",weights_only=True) for i in range(4)]
    positions=torch.cat([v["ids"] for v in all_parts])
    order=positions.argsort()
    if not torch.equal(positions[order],torch.arange(len(order))):
        raise ValueError("The complementary-view cache has missing or duplicate photos")
    views=torch.cat([v["features"] for v in all_parts])[order][gi].cuda()
    _,rgb,_=read("photo")
    native=rgb[gi]
    token_sha=sha(p/"lexical_views.py")
    if any(v["code_sha256"]!=token_sha or v["min_complete_cosine"]<.9999 for v in all_parts):
        raise ValueError("The token cache differs from the native checkpoint policy")
    draw,photo=[torch.load(p/f"{n}.pt",weights_only=True).cuda() for n in ("drawing","photo")]
    clip=torch.jit.load(CHECKPOINT,map_location="cuda").eval()
    tau=float(clip.logit_scale.exp())
    del clip
    rec=reports(native,views,draw,photo,tau)
    fold=gallery_halves(gi)
    ref_ids=np.flatnonzero(fold!=held)
    eval_ids=np.flatnonzero(fold==held)
    training=measured_laws(rec,ref_ids)
    evaluation=measured_laws(rec,eval_ids)
    not_same_word=~np.eye(601,dtype=bool)
    all_words=np.ones((601,601),dtype=bool)
    full=np.arange(601)
    left_only,right_only=word_halves()
    codes={}
    summaries={}
    def make(name,group,condition,k=32,initial=None,optimized=True,raw=False,src=full,dst=full):
        index=np.ix_(src,dst)
        def restricted(bundle):
            a,b=bundle[group]
            return condition_on_reports(a[index],b[index],condition[index])
        pos,neg=restricted(training)
        ph,nh=restricted(evaluation)
        if raw:
            reconstructed=pos
            rows,cols=np.arange(len(src)),np.arange(len(dst))
            total=kept=kl_terms(pos,neg).sum()
            history=[float(kept)]
        else:
            code=fit_code(pos,neg,k,seed=SEED,initial=initial,optimize=optimized)
            reconstructed,rows,cols=code.numerator,code.source_code,code.target_code
            kept,total,history=code.retained_kl,code.full_kl,code.objective_history
        odds=np.divide(reconstructed,neg,out=np.ones_like(neg),where=neg>0)
        held_rate=float((ph*np.log(np.maximum(odds,1e-300))).sum()-np.log((nh*odds).sum()))
        null_rate=float((nh*np.log(np.maximum(odds,1e-300))).sum()-np.log((nh*odds).sum()))
        record={"numerator":torch.from_numpy(reconstructed),"null":torch.from_numpy(neg),
                "source_words":torch.from_numpy(src),"target_words":torch.from_numpy(dst),
                "source_clusters":torch.from_numpy(rows),"target_clusters":torch.from_numpy(cols)}
        codes[name]=record
        summaries[name]={"train_retained_kl_nats":float(kept),"train_full_kl_nats":float(total),"objective":history,
                         "held_matched_log_gain_nats":held_rate,"held_independent_log_gain_nats":null_rate,
                         "held_full_kl_nats":float(kl_terms(ph,nh).sum()),"source_symbols":len(np.unique(rows)),"target_symbols":len(np.unique(cols))}
        print(json.dumps({"fit":name,"updates":len(history)-1,"held_nats":held_rate}),flush=True)
    for k in SIZES:
        make(f"code{k}","complement",not_same_word,k)
    make("raw_table","complement",not_same_word,raw=True)
    make("same_word_allowed","complement",all_words)
    make("same_patch","same_patch",not_same_word)
    make("whole_photo","whole",not_same_word)
    make("shuffled_photos","shuffled",not_same_word)
    initial=(discretize(draw.cpu().numpy(),32,SEED),discretize(photo.cpu().numpy(),32,SEED+1))
    make("text_code","complement",not_same_word,32,initial=initial,optimized=False)
    make("disjoint_vocab","complement",all_words,32,src=left_only,dst=right_only)
    make("disjoint_raw","complement",all_words,raw=True,src=left_only,dst=right_only)
    center=training["complement"]
    summary={"held":held,"reference_count":len(ref_ids),"evaluation_count":len(eval_ids),"seed":SEED,
             "same_word_mass_before_removal":{k:float(v.trace()) for k,v in zip(("paired","null"),center,strict=True)},
             "codes":summaries,"view_min_cosine":min(float(v["min_complete_cosine"]) for v in all_parts),
             "script_sha":sha(Path(__file__)),"core_sha":sha(p/"cross_view_lexical_evidence.py"),"views_sha":token_sha}
    target=p/f"lexical-code-{split}-held{held}.pt"
    temp=target.with_suffix(".tmp")
    torch.save({"codes":codes,"summary":summary,"held_columns":torch.from_numpy(eval_ids),"ref_columns":torch.from_numpy(ref_ids)},temp)
    temp.replace(target)
    (p/f"lexical-code-{split}-held{held}-report.json").write_text(json.dumps(summary,indent=2)+"\n")


@torch.inference_mode()
def score(split,part):
    setup()
    meta=torch.load(p/f"gain-budget-{split}.pt",weights_only=True,map_location="cpu")
    qi,gi=meta["query_ids"].numpy(),meta["gallery_ids"].numpy()
    truth,labels=meta["query_labels"],meta["gallery_labels"]
    folds=gallery_halves(gi)
    _,image,_=read("photo")
    _,sketch,flip=read("sketch")
    draw,photo=[torch.load(p/f"{n}.pt",weights_only=True).cuda() for n in ("drawing","photo")]
    clip=torch.jit.load(CHECKPOINT,map_location="cuda").eval()
    tau=float(clip.logit_scale.exp())
    del clip
    q=((tau*(sketch[qi]@draw.T)).softmax(1)+(tau*(flip[qi]@draw.T)).softmax(1))/2
    gallery=(tau*(image[gi]@photo.T)).softmax(1)
    mat=gallery.T.contiguous()
    indices=[]
    precomputed=[]
    for h in (0,1):
        model=torch.load(p/f"lexical-code-{split}-held{h}.pt",weights_only=True,map_location="cpu")
        if model["summary"]["core_sha"]!=sha(p/"cross_view_lexical_evidence.py") or model["summary"]["script_sha"]!=sha(Path(__file__)):
            raise ValueError("Changed code between indexing and scoring")
        col=model["held_columns"].numpy()
        if not np.array_equal(col,np.flatnonzero(folds==h)) or np.intersect1d(col,model["ref_columns"].numpy()).size:
            raise ValueError("Non-independent gallery cross-fitting")
        indices.append(torch.from_numpy(col).cuda())
        plans={}
        common_null={}
        for name,state in model["codes"].items():
            source=state["source_words"].cuda()
            target=state["target_words"].cuda()
            rows=gallery[col][:,target].double().T.contiguous()
            positive=state["numerator"].cuda()
            negative=state["null"].cuda()
            if positive.shape==(601,601) and name!="same_word_allowed" and (positive.diagonal().abs().max()>0 or negative.diagonal().abs().max()>0):
                raise ValueError("Same-name evidence leaked into the censored law")
            # Share exactly equal null matrices across resolutions and controls.
            key=(tuple(state["null"].shape),hashlib.sha256(state["null"].numpy().tobytes()).digest())
            if key not in common_null: common_null[key]=negative@rows
            plans[name]=(source,positive@rows,common_null[key])
        precomputed.append(plans)
    k=200 if split=="sketchy_2" else len(labels)
    level=torch.linspace(.75,-.75,k)
    feats=torch.stack((level,(1-level.square()).sqrt()),dim=1)
    vector=torch.tensor([[1.,0.]])
    blocks=np.array_split(np.arange((len(qi)+191)//192),SHARDS[split])[part]
    all_rows={};ids_all=[]
    for block in blocks:
        ids=np.arange(192*block,min(192*(block+1),len(qi)))
        x=q[ids]
        def record(key,score):
            ranking=score.topk(k,dim=1).indices
            result=replay(ranking,truth[ids],labels,split,vector,feats).numpy()
            all_rows.setdefault(key,[]).append(result)
            return result
        base=record("semantic",x@mat)
        if not np.array_equal(base,meta["original_KD"]["semantic"][ids].numpy()):
            raise ValueError("Full per-sketch KD-SBIR baseline differs")
        for name in precomputed[0]:
            mixed=torch.empty((len(ids),len(gi)),device="cuda",dtype=torch.float64)
            numerator=torch.empty_like(mixed) if name=="code32" else None
            for h,col in enumerate(indices):
                src,l,r=precomputed[h][name]
                evidence=x[:,src].double()
                num=evidence@l
                den=evidence@r
                if torch.any(den<=0):
                    raise ValueError("The query has zero probability under the empirical null")
                mixed[:,col]=num/den
                if numerator is not None: numerator[:,col]=num
            record(name,mixed)
            if numerator is not None: record("numerator_only",numerator)
        ids_all.append(ids)
    result=p/f"lexical-score-{split}-part{part}.npz"
    np.savez_compressed(result,query_ids=np.concatenate(ids_all),labels=truth[np.concatenate(ids_all)].numpy(),
                        code_sha=np.array(sha(Path(__file__))),**{k:np.concatenate(v) for k,v in all_rows.items()})
    print(json.dumps({"queries":sum(map(len,ids_all)),"sha":sha(result)}),flush=True)


def merge(split):
    shards=[np.load(p/f"lexical-score-{split}-part{k}.npz",allow_pickle=False) for k in range(SHARDS[split])]
    if any(v["code_sha"].item()!=sha(Path(__file__)) for v in shards):
        raise ValueError("Different scorer revision")
    data={k:np.concatenate([v[k] for v in shards]) for k in shards[0].files if k!="code_sha"}
    meta=json.loads((p/f"gain-budget-{split}.json").read_bytes())
    if not np.array_equal(data["query_ids"],np.arange(meta["queries"])):
        raise ValueError("Queries missing from full unseen split")
    labels=data["labels"];base=data["semantic"]
    methods=[k for k in data if k not in ("labels","query_ids")]
    metrics={name:(100*data[name].mean(0)).tolist() for name in methods}
    if metrics["semantic"]!=meta["global_KD_percents"]["semantic"]:
        raise ValueError("Official full baseline differs")
    summaries=[json.loads((p/f"lexical-code-{split}-held{h}-report.json").read_bytes()) for h in (0,1)]
    baselines={k:pair_contrast(data[k],base,labels) for k in methods if k!="semantic"}
    out=p/f"lexical-score-{split}.npz"
    np.savez_compressed(out,**data)
    report={"split":split,"seed":SEED,"queries":len(labels),"gallery":meta["gallery"],"metric_rows":metrics,"deltas":baselines,
            "main_control_deltas":{k:pair_contrast(data["code32"],data[k],labels) for k in ("raw_table","same_patch","same_word_allowed",
                      "whole_photo","shuffled_photos","text_code","numerator_only")},"fit_summaries":summaries,
            "archive_sha256":sha(out),"core_sha256":sha(p/"cross_view_lexical_evidence.py"),"scorer_sha256":sha(Path(__file__)),
            "views_sha256":sha(p/"lexical_views.py"),"kd_sha256":sha(p/"kd_eval.py")}
    (p/f"lexical-score-{split}.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(metrics),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("split",choices=tuple(SHARDS))
    cli.add_argument("stage",choices=("fit","score","merge"))
    cli.add_argument("index",nargs="?",type=int,default=0)
    args=cli.parse_args()
    if args.stage=="fit": fit(args.split,args.index)
    elif args.stage=="merge": merge(args.split)
    else: score(args.split,args.index)
