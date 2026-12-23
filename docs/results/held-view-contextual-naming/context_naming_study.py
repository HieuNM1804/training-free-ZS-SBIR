"""Rank all unseen gallery images with genuine and additive two-noun CLIP probes."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import normalize

from choice_set_study import as_sets, parameters
from gain_budget import replay, sha
from geometry import p, read
from held_view_contextual_naming import context_reports
from lexical_study import SEED, SHARDS, setup
from prompt_invariant_choices import class_evidence, query_bayes_factor
from semantic_measurement_budget import pair_contrast
from semantic_measurement_target import gallery_halves


@torch.inference_mode()
def combine():
    setup()
    text = torch.empty((601,601,512),dtype=torch.float16,device="cuda")
    sources,anchors = [],[]
    raw = sha(p/"context_naming_encode.py")
    ids_all = []
    for i in range(4):
        rel = p/f"ctx-text-{i}.npy"
        info = json.loads((p/f"ctx-text-{i}.json").read_bytes())
        if info["code_sha"]!=raw or info["sha256"]!=sha(rel) or info["words_sha"]!=sha(p/"words.json"):
            raise ValueError("Text input or encoder mismatch")
        ids = np.array(info["ids"])
        ids_all.extend(ids)
        text[ids] = torch.from_numpy(np.load(rel,allow_pickle=False)).cuda()
        sources.append(info["sha256"])
        anchors.append(info["min_single_cosine"])
    if not np.array_equal(np.sort(ids_all),np.arange(601)):
        raise ValueError("Text regions overlap or have incomplete coverage")
    text = (text.float()+text.transpose(0,1).float())/2
    text = text.half()
    means = text.float().mean(1)
    grand = means.mean(0)
    total = torch.zeros((),device=text.device,dtype=torch.float64)
    residual = torch.zeros_like(total)
    for i in range(0,601,32):
        t = text[i:i+32].double()
        re = t-means[i:i+32,None,:]-means[None,:,:]+grand
        residual += re.square().sum()
        total += (t-grand).square().sum()
    dest = p/"ctx-symmetric.pt"
    torch.save({"table":text.cpu(),"means":means.cpu(),"input_sha256":sources,"encoder_sha256":raw},dest.with_suffix(".tmp"))
    dest.with_suffix(".tmp").replace(dest)
    report = {"ordered_prompts":601*601,"number_of_private_contexts":601,"min_native_single_cosine":min(anchors),
              "interaction_fraction_of_centered_energy":float(residual/total),"sha256":sha(dest),
              "weights_sha256":info["weights_sha"],"words_sha256":info["words_sha"],"encoder_sha256":raw,
              "text_encoder_seconds":[json.loads((p/f"ctx-text-{i}.json").read_bytes())["elapsed"] for i in range(4)]}
    (p/"ctx-text-bank-report.json").write_text(json.dumps(report))
    print(json.dumps(report),flush=True)


def read_views():
    parts = [torch.load(p/f"ctx-views-{i}.pt",map_location="cpu",weights_only=True) for i in range(4)]
    idx = torch.cat([v["ids"] for v in parts])
    sort = idx.argsort()
    if not torch.equal(idx[sort],torch.arange(len(idx))) or any(
        z["code_sha"]!=sha(p/"context_naming_encode.py") or z["seed"]!=SEED or z["min_cosine"]<.9999 for z in parts
    ):
        raise ValueError("Incomplete or mismatched query views")
    return torch.cat([z["features"] for z in parts])[sort]


@torch.inference_mode()
def score(split,part):
    setup()
    meta = torch.load(p/f"gain-budget-{split}.pt",map_location="cpu",weights_only=True)
    qi,gi = meta["query_ids"].numpy(),meta["gallery_ids"].numpy()
    y,labels = meta["query_labels"],meta["gallery_labels"]
    split_views = read_views()[qi].cuda()
    _,pic,_ = read("photo")
    _,sketch,flip = read("sketch")
    draw,photo,tau = parameters()
    x,f,g = sketch[qi],flip[qi],pic[gi]
    logits_x, logits_f = tau*(x@draw.T), tau*(f@draw.T)
    q = (logits_x.softmax(1)+logits_f.softmax(1))/2
    gal = (tau*(g@photo.T)).softmax(1).T.contiguous()
    table = torch.load(p/"ctx-symmetric.pt",map_location="cpu",weights_only=True)
    if table["encoder_sha256"]!=sha(p/"context_naming_encode.py"):
        raise ValueError("The text paired dictionary was produced by a different encoder")
    bank,means = table["table"].cuda(),table["means"].cuda()
    permutation = torch.as_tensor(np.random.default_rng(SEED).permutation(601),device=x.device)
    active = ("semantic","opposite","same_half","permuted","additive","native_halves","whole_context","whole_additive",
              "whole_with_partial_context","opposite_scale2","additive_scale2")
    plans = []
    for h in (0,1):
        code = torch.load(p/f"menu-model-{split}-{h}.pt",map_location="cpu",weights_only=True)
        cols = code["held_columns"].numpy()
        if not np.array_equal(cols,np.flatnonzero(gallery_halves(gi)==h)):
            raise ValueError("Independent gallery half differs")
        state = code["models"][128]
        count = state["sizes"].cuda()
        prior = count/count.sum()
        posterior = (32*(normalize(g[cols].double(),dim=1)@state["centers"].cuda().T)+prior.log()).softmax(1)
        word = state["reports"]["one"][0].cuda()
        reference_evidence = class_evidence(logits_x,logits_f,as_sets(code["menus"]["one"].numpy()),[word])
        plans.append((cols,word,prior,posterior,reference_evidence))
    matched = np.load(p/f"menu-choice-{split}.npz",allow_pickle=False)["one_128"]
    k = 200 if split=="sketchy_2" else len(gi)
    lev = torch.linspace(.75,-.75,k)
    feat = torch.stack((lev,(1-lev.square()).sqrt()),dim=1)
    unit = torch.tensor([[1.,0.]])
    blocks = np.array_split(np.arange((len(qi)+191)//192),SHARDS[split])[part]
    rows,used,nominated = {},[],[]
    max_permutation_error = 0.
    for b in blocks:
        ids = np.arange(b*192,min(len(qi),(b+1)*192))
        observed = torch.stack((x[ids],f[ids]),dim=1)
        prob,names,err = context_reports(split_views[ids],observed,draw,bank,means,permutation,tau)
        nominated.append(names.cpu().numpy())
        max_permutation_error = max(max_permutation_error,err)
        prob["semantic"] = q[ids]
        def record(name,scores):
            m = replay(scores.topk(k,dim=1).indices,y[ids],labels,split,unit,feat).numpy()
            rows.setdefault(name,[]).append(m)
            return m
        for name,s in prob.items():
            m = record(name,s@gal)
            if name=="semantic" and not np.array_equal(m,meta["original_KD"]["semantic"][ids].numpy()):
                raise ValueError("Per-query primary baseline mismatch")
            if name in active:
                score = torch.empty((len(ids),len(gi)),dtype=torch.float64,device=x.device)
                for cols,word,prior,posterior,reference_evidence in plans:
                    if name=="semantic":
                        evidence = reference_evidence[ids]
                    else:
                        evidence = (s.double()@word.T).log()
                    score[:,cols] = query_bayes_factor(evidence,prior,posterior)
                pm = record("pop_"+name,score)
                if name=="semantic" and not np.array_equal(pm,matched[ids]):
                    raise ValueError("Different 128-population control scores")
        used.append(ids)
    out = p/f"ctx-score-{split}-part{part}.npz"
    np.savez_compressed(out,ids=np.concatenate(used),context_nouns=np.concatenate(nominated),code_sha=np.array(sha(Path(__file__))),
                        numerical_error=np.array(max_permutation_error),**{k:np.concatenate(v) for k,v in rows.items()})
    print(json.dumps({"queries":sum(map(len,used)),"sha":sha(out)}),flush=True)


def merge(split):
    shards = [np.load(p/f"ctx-score-{split}-part{i}.npz",allow_pickle=False) for i in range(SHARDS[split])]
    if any(f["code_sha"].item()!=sha(Path(__file__)) for f in shards):
        raise ValueError("Mismatched scorer")
    meta = torch.load(p/f"gain-budget-{split}.pt",map_location="cpu",weights_only=True)
    labels = meta["query_labels"].numpy()
    data = {k:np.concatenate([f[k] for f in shards]) for k in shards[0].files if k not in ("code_sha","numerical_error")}
    if not np.array_equal(data["ids"],np.arange(len(labels))):
        raise ValueError("Missing test queries")
    metrics = {k:(100*v.mean(0)).tolist() for k,v in data.items() if k not in ("context_nouns","ids")}
    out = p/f"ctx-score-{split}.npz"
    np.savez_compressed(out,labels=labels,**data)
    report = {"split":split,"seed":SEED,"queries":len(labels),"gallery":len(meta["gallery_labels"]),"metric_rows":metrics,
              "opposite_minus":{k:pair_contrast(data["opposite"],data[k],labels) for k in metrics if k!="opposite" and not k.startswith("pop_")},
              "opposite_pop_minus":{k:pair_contrast(data["pop_opposite"],data[k],labels) for k in metrics if k.startswith("pop_") and k!="pop_opposite"},
              "agree_nouns_between_halves":float((data["context_nouns"][:,:,0]==data["context_nouns"][:,:,1]).mean()),
              "number_distinct_context_nouns":len(np.unique(data["context_nouns"])),
              "max_permutation_equivalence_error":max(float(f["numerical_error"]) for f in shards),
              "text_bank":json.loads((p/"ctx-text-bank-report.json").read_bytes()),"archive_sha256":sha(out),
              "core_sha256":sha(p/"held_view_contextual_naming.py"),"scorer_sha256":sha(Path(__file__)),"kd_sha256":sha(p/"kd_eval.py")}
    (p/f"ctx-score-{split}.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(metrics),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage",choices=("combine","score","merge"))
    parser.add_argument("split",nargs="?",choices=tuple(SHARDS))
    parser.add_argument("part",type=int,nargs="?",default=0)
    opt = parser.parse_args()
    if opt.stage=="combine":
        combine()
    elif opt.stage=="score":
        score(opt.split,opt.part)
    else:
        merge(opt.split)
