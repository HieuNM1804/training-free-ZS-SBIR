"""Verify the all-pairs blind visual index and score full KD-SBIR retrieval rankings."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from blind_ordinal_study import load_views, readers
from gain_budget import replay, sha
from geometry import p, read
from lexical_pair_potential import complete_potential, entropy_temperature
from lexical_study import CHECKPOINT, SEED, SHARDS, setup
from semantic_measurement_budget import pair_contrast
from semantic_measurement_target import gallery_halves


def parameters():
    draw, photo = [torch.load(p/f"{n}.pt",weights_only=True).cuda() for n in ("drawing","photo")]
    clip = torch.jit.load(CHECKPOINT, map_location="cuda").eval()
    tau = float(clip.logit_scale.exp())
    return draw, photo, tau


@torch.inference_mode()
def index(split, held):
    setup()
    meta = torch.load(p/f"gain-budget-{split}.pt",weights_only=True,map_location="cpu")
    gi = meta["gallery_ids"].numpy()
    halves = gallery_halves(gi)
    ref = np.flatnonzero(halves!=held)
    draw,photo,tau = parameters()
    bank = readers(load_views(gi),ref,photo,np.random.SeedSequence([SEED,held]))
    _,rgb,_ = read("photo")
    reference = rgb[gi[ref]].double()
    native = (tau * (rgb[gi[ref]] @ photo.T)).double().log_softmax(1)
    entropy = float(-(native.exp()*native).sum(1).mean())
    rotation = torch.linalg.qr(torch.randn(512,512,generator=torch.Generator().manual_seed(SEED),dtype=torch.float64))[0].cuda()
    cases = {"blind":(bank[0],None,True),"unconstrained":(bank[0],None,False),"random_axes":(bank[0],rotation,True),
             "same_patch":(bank[3],None,True),"unpaired":(bank[4],None,True)}
    artifacts,diagnostics = {},{}
    for mode,(reader,rotate,blind) in cases.items():
        matrix,check = complete_potential(reader,draw,photo,rotate,blind)
        intercept = reader.word_means - reader.word_means.mean() - matrix @ reader.center
        logits = tau * (reference @ matrix.T + intercept)
        calibration = entropy_temperature(logits,entropy)
        artifacts[mode] = {"matrix":(tau*matrix).cpu(),"intercept":(tau*intercept).cpu(),"entropy_scale":calibration}
        diagnostics[mode] = {**check,"entropy_scale":calibration,"reference_native_entropy":entropy}
    out = p/f"ordinal-full-code-{split}-{held}.pt"
    torch.save({"models":artifacts,"diagnostics":diagnostics,"seed":SEED,"held":held,
                "ref":torch.from_numpy(ref),"cols":torch.from_numpy(np.flatnonzero(halves==held)),
                "core_sha":sha(p/"lexical_pair_potential.py"), "score_sha":sha(Path(__file__))},out)
    print(json.dumps(diagnostics),flush=True)


@torch.inference_mode()
def score(split, part):
    setup()
    meta = torch.load(p/f"gain-budget-{split}.pt",weights_only=True,map_location="cpu")
    qi,gi = meta["query_ids"].numpy(),meta["gallery_ids"].numpy()
    yy,gy = meta["query_labels"],meta["gallery_labels"]
    _,rgb,_ = read("photo")
    _,sketch,flip = read("sketch")
    x,f,g = sketch[qi], flip[qi], rgb[gi]
    draw,photo,scale = parameters()
    q = ((scale*(x@draw.T)).softmax(1)+(scale*(f@draw.T)).softmax(1))/2
    gallery = (scale*(g@photo.T)).softmax(1)
    full_mat = gallery.T.contiguous()
    folds = gallery_halves(gi)
    plans = []
    for h in (0,1):
        code = torch.load(p/f"ordinal-full-code-{split}-{h}.pt",map_location="cpu",weights_only=True)
        if code["core_sha"] != sha(p/"lexical_pair_potential.py") or code["score_sha"] != sha(Path(__file__)):
            raise ValueError("Index and scorer checksums disagree")
        col = code["cols"].numpy()
        if not np.array_equal(col,np.flatnonzero(folds==h)) or np.intersect1d(col,code["ref"].numpy()).size:
            raise ValueError("Invalid gallery cross-fit")
        methods = {}
        for name,state in code["models"].items():
            w,b = state["matrix"].cuda(),state["intercept"].cuda()
            log = g[col].double() @ w.T + b
            dst = log.softmax(1).float().T.contiguous()
            methods[name] = (q,dst)
            calibrated = (log*state["entropy_scale"]).softmax(1).float().T.contiguous()
            methods[name+"_entropy"] = (q,calibrated)
            if name in ("blind","unconstrained"):
                src = (((x.double() @ w.T + b).softmax(1)+(f.double() @ w.T + b).softmax(1))/2).float()
                methods[name+"_query"] = (src,gallery[col].T.contiguous())
                methods[name+"_both"] = (src,dst)
        plans.append((col,methods))
    k = 200 if split=="sketchy_2" else len(gi)
    level = torch.linspace(.75,-.75,k)
    feat = torch.stack((level,(1-level.square()).sqrt()),dim=1)
    unit = torch.tensor([[1.,0.]])
    blocks = np.array_split(np.arange((len(qi)+191)//192),SHARDS[split])[part]
    rows,used = {},[]
    for block in blocks:
        ids = np.arange(192*block,min(192*(block+1),len(qi)))
        def record(key,score):
            rank = score.topk(k,dim=1).indices
            m = replay(rank,yy[ids],gy,split,unit,feat).numpy()
            rows.setdefault(key,[]).append(m)
            return m
        if not np.array_equal(record("semantic",q[ids]@full_mat),meta["original_KD"]["semantic"][ids].numpy()):
            raise ValueError("Baseline does not replay the exact KD metrics")
        for name in plans[0][1]:
            values = torch.empty((len(ids),len(gi)),device=x.device,dtype=q.dtype)
            for col,models in plans:
                source,target = models[name]
                values[:,col] = source[ids] @ target
            record(name,values)
        used.append(ids)
    out = p/f"ordinal-full-{split}-part{part}.npz"
    np.savez_compressed(out,indices=np.concatenate(used),sha=np.array(sha(Path(__file__))),
                        **{k:np.concatenate(v) for k,v in rows.items()})
    print(json.dumps({"n":sum(map(len,used)),"sha":sha(out)}),flush=True)


def merge(split):
    meta = torch.load(p/f"gain-budget-{split}.pt",weights_only=True,map_location="cpu")
    shards = [np.load(p/f"ordinal-full-{split}-part{i}.npz",allow_pickle=False) for i in range(SHARDS[split])]
    if any(s["sha"].item()!=sha(Path(__file__)) for s in shards):
        raise ValueError("Mismatched shards")
    data = {k:np.concatenate([s[k] for s in shards]) for k in shards[0].files if k!="sha"}
    labels = meta["query_labels"].numpy()
    if not np.array_equal(data["indices"],np.arange(len(labels))):
        raise ValueError("Incomplete query coverage")
    methods = [k for k in data if k!="indices"]
    metric = {k:(100*data[k].mean(0)).tolist() for k in methods}
    diagnostic = [torch.load(p/f"ordinal-full-code-{split}-{h}.pt",map_location="cpu",weights_only=True)["diagnostics"] for h in (0,1)]
    out = p/f"ordinal-full-{split}.npz"
    np.savez_compressed(out,labels=labels,**data)
    assessment = {"split":split,"seed":SEED,"queries":len(labels),"gallery":len(meta["gallery_labels"]),
                  "metric_rows":metric,"diagnostics":diagnostic,
                  "primary_minus":{k:pair_contrast(data["blind"],data[k],labels) for k in methods if k!="blind"},
                  "calibrated_minus":{k:pair_contrast(data["blind_entropy"],data[k],labels) for k in
                                      ("semantic","unconstrained_entropy","same_patch_entropy","random_axes_entropy","unpaired_entropy")},
                  "archive_sha256":sha(out),"scorer_sha256":sha(Path(__file__)),"core_sha256":sha(p/"lexical_pair_potential.py"),
                  "blind_core_sha256":sha(p/"blind_ordinal_transfer.py"),"kd_sha256":sha(p/"kd_eval.py")}
    (p/f"ordinal-full-{split}.json").write_text(json.dumps(assessment,indent=2)+"\n")
    print(json.dumps(metric),flush=True)


if __name__=="__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("split",choices=tuple(SHARDS))
    arg.add_argument("stage",choices=("index","score","merge"))
    arg.add_argument("part",type=int,default=0,nargs="?")
    opt = arg.parse_args()
    if opt.stage=="index":
        index(opt.split,opt.part)
    elif opt.stage=="score":
        score(opt.split,opt.part)
    else:
        merge(opt.split)
