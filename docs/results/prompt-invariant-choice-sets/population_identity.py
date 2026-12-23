"""Hold both posteriors fixed and replace 'same visual population' with a label- or public-word-defined event."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import normalize, one_hot

from choice_set_study import as_sets, parameters
from gain_budget import replay, sha
from geometry import p, read
from lexical_study import SEED, SHARDS, setup
from prompt_invariant_choices import class_evidence, query_bayes_factor
from semantic_measurement_budget import pair_contrast


def event_factors(report, prior, query_posterior, photo_posterior):
    # E[a|k] and the same empirical prior describe the latent equality event.
    marginal = prior @ report
    valid = marginal>0
    r = report[:,valid]
    return (query_posterior @ r)/marginal[valid], (photo_posterior @ r).T.contiguous()


@torch.inference_mode()
def score(split,part):
    setup()
    meta = torch.load(p/f"gain-budget-{split}.pt",weights_only=True,map_location="cpu")
    labels = meta["gallery_labels"]
    truth = meta["query_labels"]
    qi,gi = meta["query_ids"].numpy(),meta["gallery_ids"].numpy()
    _,images,_ = read("photo")
    _,sketch,flip = read("sketch")
    draw,photo,scale = parameters()
    x,f = scale*(sketch[qi] @ draw.T),scale*(flip[qi] @ draw.T)
    g = images[gi]
    pic = (scale*(g @ photo.T)).double().softmax(1)
    data = np.load(p/f"menu-choice-{split}.npz",allow_pickle=False)
    old = json.loads((p/f"menu-choice-{split}.json").read_bytes())
    if old["archive_sha256"]!=sha(p/f"menu-choice-{split}.npz"):
        raise ValueError("The one-menu reference has changed")
    groups = int(labels.max())+1
    all_classes = one_hot(labels.cuda(),groups).double()
    all_query_truth = one_hot(truth.cuda(),groups).double()
    models,notes = [],[]
    for h in (0,1):
        code = torch.load(p/f"menu-model-{split}-{h}.pt",weights_only=True,map_location="cpu")
        ref,col = code["reference"].numpy(),code["held_columns"].numpy()
        state = code["models"][128]
        cent = state["centers"].cuda()
        label = (normalize(g[ref].double(),dim=1) @ cent.T).argmax(1)
        member = one_hot(label,len(cent)).T.double()
        n = member.sum(1)
        if not torch.equal(n.cpu(),state["sizes"]):
            raise ValueError("Could not replay visual populations")
        prior = n/n.sum()
        gamma = (32*(normalize(g[col].double(),dim=1) @ cent.T)+prior.log()).softmax(1)
        full = state["reports"]["one"][0].cuda()
        evidence = class_evidence(x,f,as_sets(code["menus"]["one"].numpy()),[full])
        rho = (evidence+prior.log()).softmax(1)
        mode = torch.arange(len(n),device=gamma.device)
        rng = np.random.default_rng(np.random.SeedSequence([SEED,h]))
        true_report = (member @ all_classes[ref])/n[:,None]
        counts = prior @ true_report
        public_votes = one_hot(pic[ref].argmax(1),pic.size(1)).double()
        tables = {"true_class":true_report,
                  "shuffled_class":(member @ all_classes[ref[rng.permutation(len(ref))]])/n[:,None],
                  "permuted_visual_groups":true_report[rng.permutation(len(n))],
                  "public_soft":full, "public_votes":(member @ public_votes)/n[:,None],
                  "public_mode_name":one_hot(full.argmax(1),full.size(1)).double()}
        plans = {name:event_factors(r,prior,rho,gamma) for name,r in tables.items()}
        diagonal = (true_report.square()/counts).sum(1)
        plans["class_diagonal_only"] = (rho*diagonal, gamma.T.contiguous())
        plans["known_query_class"] = (all_query_truth/counts, (gamma @ true_report).T.contiguous())
        plans["known_candidate_class"] = ((rho @ true_report)/counts,all_classes[col].T.contiguous())
        models.append((col,evidence,prior,gamma,plans))
        proportions = ((n/n.sum()) @ true_report.max(1).values).item()
        effective = 1/(torch.einsum("k,kc->c",prior.square(),true_report.square())/counts.square())
        notes.append({"purity":proportions,"prior_effective_visual_groups_per_class":dict(zip(range(len(counts)),effective.tolist())),
                      "same_object_event_prior":float(counts.square().sum()),"label_reference_count":len(ref)})
    k = 200 if split=="sketchy_2" else len(gi)
    level = torch.linspace(.75,-.75,k)
    feat = torch.stack((level,(1-level.square()).sqrt()),dim=1)
    unit = torch.tensor([[1.,0.]])
    blocks = np.array_split(np.arange((len(qi)+191)//192),SHARDS[split])[part]
    rows,ids_all = {},[]
    for block in blocks:
        ids = np.arange(192*block,min((block+1)*192,len(qi)))
        def measure(key,scores):
            results = replay(scores.topk(k,dim=1).indices,truth[ids],labels,split,unit,feat).numpy()
            rows.setdefault(key,[]).append(results)
            return results
        values = torch.empty((len(ids),len(gi)),device=g.device,dtype=torch.float64)
        for col,evidence,prior,gamma,_ in models:
            values[:,col] = query_bayes_factor(evidence[ids],prior,gamma)
        if not np.array_equal(measure("same_visual_group",values),data["one_128"][ids]):
            raise ValueError("Different query or photo posterior from the full one-menu control")
        for name in (*models[0][-1],"class_cross_groups_only"):
            for col,_,_,_,plans in models:
                if name=="class_cross_groups_only":
                    a,b = plans["true_class"]
                    c,d = plans["class_diagonal_only"]
                    vv = a[ids] @ b - c[ids] @ d
                    if vv.min() < -1e-10:
                        raise ValueError("The cross-population class event became negative")
                    values[:,col] = vv.clamp_min(0)
                else:
                    a,b = plans[name]
                    values[:,col] = a[ids] @ b
            measure(name,values)
        ids_all.append(ids)
    output = p/f"population-event-{split}-part{part}.npz"
    np.savez_compressed(output,ids=np.concatenate(ids_all),code=np.array(sha(Path(__file__))),**{n:np.concatenate(v) for n,v in rows.items()})
    if part==0:
        (p/f"population-event-{split}-groups.json").write_text(json.dumps(notes))
    print(json.dumps({"sha":sha(output),"queries":sum(map(len,ids_all))}),flush=True)


def merge(split):
    meta = torch.load(p/f"gain-budget-{split}.pt",weights_only=True,map_location="cpu")
    labels = meta["query_labels"].numpy()
    parts = [np.load(p/f"population-event-{split}-part{i}.npz",allow_pickle=False) for i in range(SHARDS[split])]
    if any(v["code"].item()!=sha(Path(__file__)) for v in parts):
        raise ValueError("Mismatched evaluation revisions")
    data = {k:np.concatenate([v[k] for v in parts]) for k in parts[0].files if k!="code"}
    if not np.array_equal(data["ids"],np.arange(len(labels))):
        raise ValueError("Incomplete unseen split")
    data["semantic"] = meta["original_KD"]["semantic"].numpy()
    metric = {k:(100*v.mean(0)).tolist() for k,v in data.items() if k!="ids"}
    out = p/f"population-event-{split}.npz"
    np.savez_compressed(out,labels=labels,**data)
    report = {"split":split,"queries":len(labels),"gallery":len(meta["gallery_labels"]),"seed":SEED,
              "metric_rows":metric,"event_minus_same_visual_group":{k:pair_contrast(data[k],data["same_visual_group"],labels) for k in metric if k!="same_visual_group"},
              "groups":json.loads((p/f"population-event-{split}-groups.json").read_bytes()),"archive_sha256":sha(out),
              "scorer_sha256":sha(Path(__file__)),"kd_sha256":sha(p/"kd_eval.py")}
    (p/f"population-event-{split}.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(metric),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("split",choices=tuple(SHARDS))
    parser.add_argument("part",type=int)
    opt = parser.parse_args()
    if opt.part<0:
        merge(opt.split)
    else:
        score(opt.split,opt.part)
