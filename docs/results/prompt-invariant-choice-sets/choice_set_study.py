"""Run the controlled word-choice study on both original complete Sketchy splits."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import normalize

from gain_budget import replay, sha
from geometry import p, read
from lexical_study import CHECKPOINT, SEED, SHARDS, setup
from prompt_invariant_choices import balanced_menus, class_evidence, class_reports, odds_rms, query_bayes_factor, visual_populations
from semantic_measurement_budget import pair_contrast
from semantic_measurement_target import gallery_halves


def parameters():
    draw, photo = [torch.load(p/f"{n}.pt",weights_only=True).cuda() for n in ("drawing","photo")]
    model = torch.jit.load(CHECKPOINT,map_location="cuda").eval()
    return draw, photo, float(model.logit_scale.exp())


def partitions(draw, photo):
    change = (draw.double()-photo.double()).cpu().numpy()
    average = ((draw.double()+photo.double())/2).cpu().numpy()
    result = {"one":np.zeros(len(draw),dtype=np.int64)}
    for count in (2,4,8):
        result[f"shift{count}"] = balanced_menus(change,count,SEED)
    result["random4"] = balanced_menus(change,4,SEED,random_only=True)
    result["meaning4"] = balanced_menus(average,4,SEED)
    for labels in result.values():
        counts = np.bincount(labels)
        if counts.max()-counts.min()>1 or counts.sum()!=len(draw):
            raise ValueError("Incorrect choice set sizes")
    return result


def as_sets(labels):
    return [torch.as_tensor(np.flatnonzero(labels==i),device="cuda") for i in range(labels.max()+1)]


def check_invariance(logits, groups):
    sets = as_sets(groups)
    bias = torch.arange(len(sets),device=logits.device,dtype=torch.float64)*5.
    v = logits[:64].double()
    modified = v + bias[groups]
    residual = max(float((v[:,s].softmax(1)-modified[:,s].softmax(1)).abs().max()) for s in sets)
    if residual>1e-12:
        raise ValueError("Within-choice probabilities changed under a group-wide shift")
    return residual


@torch.inference_mode()
def fit(split,held):
    setup()
    meta = torch.load(p/f"gain-budget-{split}.pt",weights_only=True,map_location="cpu")
    gi = meta["gallery_ids"].numpy()
    fold = gallery_halves(gi)
    ref,cols = np.flatnonzero(fold!=held),np.flatnonzero(fold==held)
    _,rgb,_ = read("photo")
    gallery = rgb[gi]
    draw,photo,scale = parameters()
    options = partitions(draw,photo)
    logits = scale*(gallery[ref] @ photo.T)
    models = {}
    reports = {}
    for count in (32,128,512):
        center,member = visual_populations(gallery[ref],count,np.random.SeedSequence([SEED,count,held]))
        n = member.sum(1)
        family = {}
        null = np.random.default_rng(np.random.SeedSequence([SEED,held,0])).permutation(len(ref))
        for spec,labels in options.items():
            if count!=128 and spec not in ("one","shift4","random4"):
                continue
            sets = as_sets(labels)
            conditioned, pooled, gap = class_reports(logits,member,sets)
            family[spec] = [z.cpu() for z in conditioned]
            report = {"reference_average_total_variation_between_conditioning_orders":gap,
                      "max_error_under_group_shift":check_invariance(logits,labels)}
            if spec=="shift4" and count==128:
                family["pooled4"] = [z.cpu() for z in pooled]
                shuffled,_,_ = class_reports(logits[null],member,sets)
                family["shuffled4"] = [z.cpu() for z in shuffled]
            reports[f"{count}_{spec}"] = report
        models[count] = {"centers":center.cpu(),"sizes":n.cpu(),"reports":family}
    index = {"models":models,"menus":{k:torch.from_numpy(v) for k,v in options.items()},
             "diagnostics":reports,"reference":torch.from_numpy(ref),"held_columns":torch.from_numpy(cols),
             "core_sha":sha(p/"prompt_invariant_choices.py"),"score_sha":sha(Path(__file__))}
    out = p/f"menu-model-{split}-{held}.pt"
    torch.save(index,out)
    print(json.dumps({"members":len(ref), "held":held, "sha":sha(out)}),flush=True)


def evidence_for_fold(index,x,f,gallery,fold,h):
    if index["score_sha"]!=sha(Path(__file__)) or index["core_sha"]!=sha(p/"prompt_invariant_choices.py"):
        raise ValueError("Index and evaluator differ")
    cols = index["held_columns"].numpy()
    if not np.array_equal(cols,np.flatnonzero(fold==h)) or np.intersect1d(cols,index["reference"].numpy()).size:
        raise ValueError("Invalid held-out gallery")
    menus = {k:as_sets(v.numpy()) for k,v in index["menus"].items()}
    menus["pooled4"] = menus["shuffled4"] = menus["shift4"]
    plans = {}
    for count,code in index["models"].items():
        n = code["sizes"].cuda()
        prior = n/n.sum()
        vmf = normalize(gallery[cols].double(),dim=1) @ code["centers"].cuda().T
        posterior = (32*vmf+prior.log()).softmax(1)
        for name,report in code["reports"].items():
            evidence = class_evidence(x,f,menus[name],[v.cuda() for v in report])
            plans[f"{name}_{count}"] = (evidence,prior,posterior)
    return cols,plans


def diagnose(meta,raw_sketch,raw_photo,draw,photo,scale,menus):
    owner = meta["source_ids_in_gallery"].numpy()
    labels = meta["gallery_labels"].numpy()
    source = np.unique(owner)
    peers,foils = np.empty(len(labels),np.int64),np.empty(len(labels),np.int64)
    rng = np.random.default_rng(SEED)
    for c in np.unique(labels):
        within = rng.permutation(source[labels[source]==c])
        peers[within] = np.roll(within,1)
        foils[within] = rng.choice(source[labels[source]!=c],size=len(within),replace=True)
    source_sketch = scale*(raw_sketch @ draw.T)
    photo_logits = scale*(raw_photo @ photo.T)
    cases = {"template_on_photo":scale*(raw_photo @ (draw-photo).T),
             "template_on_sketch":scale*(raw_sketch @ (draw-photo).T),
             "same_source":source_sketch-photo_logits[owner],
             "same_class_different_source":source_sketch-photo_logits[peers[owner]],
             "wrong_class_source":source_sketch-photo_logits[foils[owner]]}
    if (peers[owner]==owner).any() or (labels[foils[owner]]==labels[owner]).any():
        raise ValueError("Invalid post-ranking diagnostic controls")
    return {key:{name:float(odds_rms(z,as_sets(groups.numpy())).mean()) for name,groups in menus.items()} for key,z in cases.items()}


@torch.inference_mode()
def score(split,part):
    setup()
    meta = torch.load(p/f"gain-budget-{split}.pt",weights_only=True,map_location="cpu")
    qi,gi = meta["query_ids"].numpy(),meta["gallery_ids"].numpy()
    y,labels = meta["query_labels"],meta["gallery_labels"]
    folds = gallery_halves(gi)
    _,rgb,_ = read("photo")
    _,sketch,flip = read("sketch")
    g = rgb[gi]
    draw,photo,scale = parameters()
    x,f = scale*(sketch[qi] @ draw.T),scale*(flip[qi] @ draw.T)
    px = (x.softmax(1)+f.softmax(1))/2
    target = scale*(g @ photo.T)
    gmat = target.softmax(1).T.contiguous()
    plans = []
    for h in (0,1):
        code = torch.load(p/f"menu-model-{split}-{h}.pt",weights_only=True,map_location="cpu")
        if h==0:
            menus = code["menus"]
        elif any(not torch.equal(v,menus[k]) for k,v in code["menus"].items()):
            raise ValueError("The text-only choices changed when switching gallery half")
        plans.append(evidence_for_fold(code,x,f,g,folds,h))
    direct = {}
    for spec in ("shift4","random4","meaning4"):
        sets = as_sets(menus[spec].numpy())
        direct[spec] = [(w,target[:,w].double().softmax(1).T.contiguous()) for w in sets]
    k = 200 if split=="sketchy_2" else len(g)
    level = torch.linspace(.75,-.75,k)
    feat = torch.stack((level,(1-level.square()).sqrt()),dim=1)
    unit = torch.tensor([[1.,0.]])
    blocks = np.array_split(np.arange((len(qi)+191)//192),SHARDS[split])[part]
    rows,used = {},[]
    for block in blocks:
        ids = np.arange(192*block,min((block+1)*192,len(qi)))
        def record(key,scores):
            m = replay(scores.topk(k,dim=1).indices,y[ids],labels,split,unit,feat).numpy()
            rows.setdefault(key,[]).append(m)
            return m
        if not np.array_equal(record("semantic",px[ids]@gmat),meta["original_KD"]["semantic"][ids].numpy()):
            raise ValueError("The original KD baseline differs at this query")
        for name in plans[0][1]:
            value = torch.empty((len(ids),len(gi)),device=x.device,dtype=torch.float64)
            for col,models in plans:
                evidence,prior,posterior = models[name]
                value[:,col] = query_bayes_factor(evidence[ids],prior,posterior)
            record(name,value)
        for name,terms in direct.items():
            values = 0.
            for w,mat in terms:
                q = (x[ids][:,w].double().softmax(1)+f[ids][:,w].double().softmax(1))/2
                values = values+(q @ mat).log()
            record("single_photo_"+name,values)
        used.append(ids)
    result = p/f"menu-choice-{split}-part{part}.npz"
    np.savez_compressed(result,ids=np.concatenate(used),code=np.array(sha(Path(__file__))),**{k:np.concatenate(v) for k,v in rows.items()})
    if part==0:
        diagnostic = diagnose(meta,(sketch[qi]+flip[qi])/2,g,draw,photo,scale,menus)
        (p/f"menu-diagnostic-{split}.json").write_text(json.dumps(diagnostic))
    print(json.dumps({"queries":sum(map(len,used)),"sha":sha(result)}),flush=True)


def merge(split):
    meta = torch.load(p/f"gain-budget-{split}.pt",weights_only=True,map_location="cpu")
    parts = [np.load(p/f"menu-choice-{split}-part{i}.npz",allow_pickle=False) for i in range(SHARDS[split])]
    if any(v["code"].item()!=sha(Path(__file__)) for v in parts):
        raise ValueError("Scorer changed")
    data = {k:np.concatenate([v[k] for v in parts]) for k in parts[0].files if k!="code"}
    labels = meta["query_labels"].numpy()
    if not np.array_equal(data["ids"],np.arange(len(labels))):
        raise ValueError("Missing full unseen query")
    metrics = {k:(100*v.mean(0)).tolist() for k,v in data.items() if k!="ids"}
    focal = data["shift4_128"]
    models = [torch.load(p/f"menu-model-{split}-{h}.pt",weights_only=True,map_location="cpu") for h in (0,1)]
    out = p/f"menu-choice-{split}.npz"
    np.savez_compressed(out,labels=labels,**data)
    compact = p/f"menu-membership-{split}.npz"
    np.savez_compressed(compact,**{k:v.numpy() for k,v in models[0]["menus"].items()})
    report = {"split":split,"seed":SEED,"queries":len(labels),"gallery":len(meta["gallery_labels"]),
              "metric_rows":metrics,"primary_minus":{k:pair_contrast(focal,data[k],labels) for k in metrics if k!="shift4_128"},
              "odds_rms":json.loads((p/f"menu-diagnostic-{split}.json").read_bytes()),
              "index_diagnostics":[m["diagnostics"] for m in models],"archive_sha256":sha(out),"menus_sha256":sha(compact),
              "core_sha256":sha(p/"prompt_invariant_choices.py"),"scorer_sha256":sha(Path(__file__)),"kd_sha256":sha(p/"kd_eval.py")}
    (p/f"menu-choice-{split}.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(metrics),flush=True)


if __name__=="__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("split",choices=tuple(SHARDS))
    arg.add_argument("stage",choices=("index","score","merge"))
    arg.add_argument("part",type=int,default=0,nargs="?")
    opt = arg.parse_args()
    if opt.stage=="index":
        fit(opt.split,opt.part)
    elif opt.stage=="score":
        score(opt.split,opt.part)
    else:
        merge(opt.split)
