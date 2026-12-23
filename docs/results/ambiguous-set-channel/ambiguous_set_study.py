"""Evaluate the latent one-subject report against matched full-gallery controls."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import normalize

from ambiguous_set_channel import report_likelihood, sampled_sets
from choice_set_study import as_sets, parameters
from gain_budget import replay, sha
from geometry import p, read
from lexical_study import SEED, SHARDS, setup
from prompt_invariant_choices import class_evidence, query_bayes_factor
from semantic_measurement_budget import pair_contrast


def small_check():
    b = np.array([.05,.1,.17,.28,.4])
    theta = np.array([[.31,.22,.17,.22,.08],[.08,.13,.31,.07,.41]])
    sets = list(itertools.combinations(range(len(b)),3))
    l,ln = [],[]
    for s in sets:
        probability = np.zeros(len(theta))
        null = 0.
        for u in s:
            for v,w in itertools.permutations([i for i in s if i!=u]):
                factor = b[v]*b[w]/((1-b[u])*(1-b[u]-b[v]))
                probability += theta[:,u]*factor
                null += b[u]*factor
        l.append(probability)
        ln.append(null)
    direct = report_likelihood(torch.tensor(sets,device="cuda"),torch.tensor(theta,device="cuda"),torch.tensor(b,device="cuda"))
    discrepancy = np.max(np.abs(direct.cpu().numpy()-np.array(l)/np.array(ln)[:,None]))
    if discrepancy>1e-12 or np.max(np.abs(np.sum(l,axis=0)-1))>1e-12 or abs(sum(ln)-1)>1e-12:
        raise ValueError("Partial-report probabilities fail enumeration or normalization")
    return float(discrepancy)


@torch.inference_mode()
def score(split,part):
    setup()
    check = small_check()
    meta = torch.load(p/f"gain-budget-{split}.pt",weights_only=True,map_location="cpu")
    qi,gi = meta["query_ids"].numpy(),meta["gallery_ids"].numpy()
    labels,truth = meta["gallery_labels"],meta["query_labels"]
    _,img,_ = read("photo")
    _,x,f = read("sketch")
    draw,photo,tau = parameters()
    g = img[gi]
    qa,qb = tau*(x[qi]@draw.T),tau*(f[qi]@draw.T)
    q = (qa.softmax(1)+qb.softmax(1))/2
    names = q.argsort(dim=1,descending=True,stable=True)[:,:8]
    full_target = (tau*(g@photo.T)).softmax(1).T.contiguous()
    raw_drawing = (tau*(g@draw.T)).double().softmax(1)
    models = []
    for held in (0,1):
        code = torch.load(p/f"menu-model-{split}-{held}.pt",weights_only=True,map_location="cpu")
        col,ref = code["held_columns"].numpy(),code["reference"].numpy()
        if np.intersect1d(col,ref).size:
            raise ValueError("Overlapping populations and held candidates")
        state = code["models"][128]
        theta = state["reports"]["one"][0].cuda()
        prior = state["sizes"].cuda()
        prior = prior/prior.sum()
        photo_post = (32*(normalize(g[col].double(),dim=1)@state["centers"].cuda().T)+prior.log()).softmax(1)
        full = class_evidence(qa,qb,as_sets(code["menus"]["one"].numpy()),[theta])
        source_b = raw_drawing[ref].mean(0)
        target_b = prior @ theta
        models.append((col,theta,prior,photo_post,full,source_b,target_b))
    old = np.load(p/f"menu-choice-{split}.npz",allow_pickle=False)["one_128"]
    amount = 200 if split=="sketchy_2" else len(gi)
    rank = torch.linspace(.75,-.75,amount)
    feat = torch.stack((rank,(1-rank.square()).sqrt()),dim=1)
    unit = torch.tensor([[1.,0.]])
    subset = np.array_split(np.arange((len(qi)+191)//192),SHARDS[split])[part]
    rows,all_ids = {},[]
    for block in subset:
        ids = np.arange(192*block,min(192*(1+block),len(qi)))
        index = names[ids]
        mc = sampled_sets(q[ids],4,64,ids)
        def record(name,scores):
            vals = replay(scores.topk(amount,dim=1).indices,truth[ids],labels,split,unit,feat).numpy()
            rows.setdefault(name,[]).append(vals)
            return vals
        if not np.array_equal(record("semantic",q[ids]@full_target),meta["original_KD"]["semantic"][ids].numpy()):
            raise ValueError("Semantic per-query replay failed")
        matrices = {}
        for col,theta,prior,post,full,bd,bp in models:
            def add(tag,likelihood):
                if tag not in matrices:
                    matrices[tag] = torch.empty((len(ids),len(gi)),device=g.device,dtype=torch.float64)
                matrices[tag][:,col] = query_bayes_factor(likelihood.log(),prior,post)
            if "pop_semantic" not in matrices:
                matrices["pop_semantic"] = torch.empty((len(ids),len(gi)),device=g.device,dtype=torch.float64)
            matrices["pop_semantic"][:,col] = query_bayes_factor(full[ids],prior,post)
            for k in (2,4,8):
                top = index[:,:k]
                set_law = report_likelihood(top,theta,bd)
                add(f"one_subject_{k}",set_law)
                select = theta.T[top]
                base = q[ids].gather(1,top).double()
                add(f"top_weighted_{k}",(select*base[:,:,None]).sum(1))
                add(f"all_subjects_{k}",select.log().mean(1).exp())
                if k==4:
                    add("no_frequency",select.mean(1))
                    add("with_replacement",(select/bd[top][:,:,None]).mean(1))
                    add("ordered",report_likelihood(top,theta,bd,keep_order=True))
                    add("photo_background",report_likelihood(top,theta,bp))
                    mass = report_likelihood(mc,theta,bd).mean(1)
                    add("sampled_sets",mass)
                    add("sampled_uniform",theta.T[mc].mean((1,2)))
            add("top_one",theta.T[index[:,0]])
        for key,values in matrices.items():
            metric = record(key,values)
            if key=="pop_semantic" and not np.array_equal(metric,old[ids]):
                raise ValueError("The original gallery population reader changed")
        all_ids.append(ids)
    out = p/f"ambiguous-set-{split}-part{part}.npz"
    np.savez_compressed(out,ids=np.concatenate(all_ids),code=np.array(sha(Path(__file__))),enumeration_error=np.array(check),
                        **{k:np.concatenate(v) for k,v in rows.items()})
    print(json.dumps({"sha":sha(out),"queries":sum(map(len,all_ids))}),flush=True)


def merge(split):
    meta = torch.load(p/f"gain-budget-{split}.pt",weights_only=True,map_location="cpu")
    slabs = [np.load(p/f"ambiguous-set-{split}-part{i}.npz",allow_pickle=False) for i in range(SHARDS[split])]
    if any(v["code"].item()!=sha(Path(__file__)) for v in slabs):
        raise ValueError("Different analysis scripts")
    data = {k:np.concatenate([v[k] for v in slabs]) for k in slabs[0].files if k not in ("code","enumeration_error")}
    labels = meta["query_labels"].numpy()
    if not np.array_equal(data["ids"],np.arange(len(labels))):
        raise ValueError("Incomplete full unseen results")
    metric = {k:(v.mean(0)*100).tolist() for k,v in data.items() if k!="ids"}
    out = p/f"ambiguous-set-{split}.npz"
    np.savez_compressed(out,labels=labels,**data)
    rep = {"split":split,"seed":SEED,"queries":len(labels),"gallery":len(meta["gallery_labels"]),"metric_rows":metric,
           "main_minus":{k:pair_contrast(data["one_subject_4"],data[k],labels) for k in metric if k!="one_subject_4"},
           "sampled_minus":{k:pair_contrast(data["sampled_sets"],data[k],labels) for k in
                            ("pop_semantic","semantic","sampled_uniform","with_replacement")},
           "max_enumeration_error":max(float(v["enumeration_error"]) for v in slabs),"archive_sha256":sha(out),
           "core_sha256":sha(p/"ambiguous_set_channel.py"),"scorer_sha256":sha(Path(__file__)),"kd_sha256":sha(p/"kd_eval.py")}
    (p/f"ambiguous-set-{split}.json").write_text(json.dumps(rep,indent=2)+"\n")
    print(json.dumps(metric),flush=True)


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("split",choices=tuple(SHARDS))
    cli.add_argument("part",type=int)
    opt = cli.parse_args()
    if opt.part<0:
        merge(opt.split)
    else:
        score(opt.split,opt.part)
