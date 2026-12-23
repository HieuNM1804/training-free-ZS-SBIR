"""Full independent-query benchmark and a separate, label-based test of ordinal recovery."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from blind_ordinal_transfer import ConditionalReader, contest_axes, permute_report, two_view_moments
from gain_budget import replay, sha
from geometry import p, read
from lexical_study import CHECKPOINT, SEED, SHARDS, setup
from semantic_measurement_budget import pair_contrast
from semantic_measurement_target import gallery_halves


MODES = ("blind", "blind_low_ridge", "blind_high_ridge", "unconstrained", "random_axes",
         "same_patch", "unpaired", "native_photo", "gallery_mean")


def load_views(ids):
    parts = [torch.load(p / f"lexical-views-{i}.pt", map_location="cpu", weights_only=True) for i in range(4)]
    index = torch.cat([s["ids"] for s in parts])
    order = index.argsort()
    if not torch.equal(index[order], torch.arange(len(order))):
        raise ValueError("Missing or duplicate gallery view")
    if any(s["min_complete_cosine"] < .9999 or s["code_sha256"] != sha(p/"lexical_views.py") for s in parts):
        raise ValueError("Inconsistent token encoder")
    return torch.cat([s["features"] for s in parts])[order][ids].cuda()


def readers(views, ids, photo, seed):
    left, right = views[ids].unbind(1)
    mu, cov, cross = two_view_moments(left, right)
    paired = [ConditionalReader.from_moments(mu, cov, cross, photo, r) for r in (1., .1, 10.)]
    shuffle = np.random.default_rng(seed).permutation(len(ids))
    _, _, broken = two_view_moments(left, right[shuffle])
    for matrix in (cov, broken):
        paired.append(ConditionalReader.from_moments(mu, cov, matrix, photo, 1.))
    return paired


def forecasts(bank, x, words, photo_words, axes, rotated):
    main, low, high, same, broken = bank
    return {"blind":main.predict(x,words,axes), "blind_low_ridge":low.predict(x,words,axes),
            "blind_high_ridge":high.predict(x,words,axes), "unconstrained":main.predict(x,words),
            "random_axes":main.predict(x,words,rotated @ axes), "same_patch":same.predict(x,words,axes),
            "unpaired":broken.predict(x,words,axes), "native_photo":(photo_words @ x[:,:,None]).squeeze(2),
            "gallery_mean":main.word_means[words]}


def peer_means(meta, photos):
    # Used only to score the forecasts after their inference. No returned value enters a ranking.
    owner = meta["source_ids_in_gallery"].numpy()
    label = meta["gallery_labels"].numpy()
    unique = np.unique(owner)
    centers = torch.stack([photos[unique[label[unique] == c]].double().sum(0) for c in range(label.max()+1)])
    counts = np.bincount(label[unique])
    if counts.min() < 2:
        raise ValueError("Missing independent same-class object")
    return (centers[label[owner]] - photos[owner].double()) / torch.as_tensor(counts[label[owner]] - 1, device=photos.device)[:,None]


def pair_accuracy(scores, target):
    i,j = torch.triu_indices(scores.shape[1],scores.shape[1],offset=1,device=scores.device)
    product = (scores[:,i]-scores[:,j]) * (target[:,i]-target[:,j])
    return ((product > 0).double() + .5 * (product == 0).double()).mean(1)


@torch.inference_mode()
def score(split, part):
    setup()
    meta = torch.load(p/f"gain-budget-{split}.pt",weights_only=True,map_location="cpu")
    qi,gi = meta["query_ids"].numpy(),meta["gallery_ids"].numpy()
    truth,labels = meta["query_labels"],meta["gallery_labels"]
    views = load_views(gi)
    folds = gallery_halves(gi)
    refs = [np.flatnonzero(folds!=h) for h in (0,1)]
    cols = [np.flatnonzero(folds==h) for h in (0,1)]
    _,rgb,_ = read("photo")
    photos = rgb[gi]
    _,sketch,flip = read("sketch")
    draw,photo = [torch.load(p/f"{role}.pt",weights_only=True).cuda() for role in ("drawing","photo")]
    clip = torch.jit.load(CHECKPOINT,map_location="cuda").eval()
    scale = float(clip.logit_scale.exp())
    del clip
    banks = [readers(views,idx,photo,np.random.SeedSequence([SEED,h])) for h,idx in enumerate(refs)]
    rotation = torch.linalg.qr(torch.randn(512,512,generator=torch.Generator().manual_seed(SEED),dtype=torch.float64))[0].cuda()
    query = ((scale * (sketch[qi] @ draw.T)).softmax(1) + (scale * (flip[qi] @ draw.T)).softmax(1)) / 2
    raw = (sketch[qi].double() + flip[qi].double()) / 2
    g = (scale*(photos @ photo.T)).softmax(1)
    full_g = g.T.contiguous()
    half_g = [g[c].T.contiguous() for c in cols]
    oracle = peer_means(meta,photos)
    k = 200 if split=="sketchy_2" else len(gi)
    level = torch.linspace(.75,-.75,k)
    feats = torch.stack((level,(1-level.square()).sqrt()),dim=1)
    unit = torch.tensor([[1.,0.]])
    blocks = np.array_split(np.arange((len(qi)+191)//192),SHARDS[split])[part]
    rows, diagnostics, used = {}, {}, []
    max_invariance_error = 0.
    for block in blocks:
        ids = np.arange(192*block,min(192*(block+1),len(qi)))
        q,x = query[ids],raw[ids]
        words = q.argsort(dim=1,descending=True,stable=True)[:,1:8]
        source, target = draw[words].double(), photo[words].double()
        axes = contest_axes(source,target)
        pred = [forecasts(bank,x,words,target,axes,rotation) for bank in banks]
        # Add a large, deterministic perturbation in the forbidden span at the actual query.
        direction = torch.linspace(-1.,1.,axes.size(2),device=axes.device,dtype=axes.dtype)
        altered = x + axes @ direction
        error = (banks[0][0].predict(altered,words,axes) - pred[0]["blind"]).abs().max().item()
        max_invariance_error = max(max_invariance_error,error)
        if error > 1e-8:
            raise ValueError(f"Leakage of a forbidden text contrast: {error}")
        def metric(key, scores):
            ranks = scores.topk(k,dim=1).indices
            out = replay(ranks,truth[ids],labels,split,unit,feats).numpy()
            rows.setdefault(key,[]).append(out)
            return out
        base = metric("semantic",q @ full_g)
        if not np.array_equal(base,meta["original_KD"]["semantic"][ids].numpy()):
            raise ValueError("Semantic baseline mismatch for at least one query")
        expected = (target @ oracle[ids,:,None]).squeeze(2)
        diagnostics.setdefault("semantic",[]).append(pair_accuracy(q.gather(1,words).double(),expected).cpu().numpy())
        for name in MODES:
            combined = torch.empty((len(ids),len(gi)),device=x.device,dtype=g.dtype)
            rates = []
            for h in (0,1):
                forecast = pred[h][name]
                transformed = permute_report(q,words,forecast)
                if not torch.equal(transformed.gather(1,words).sort(1).values,q.gather(1,words).sort(1).values):
                    raise ValueError("The multiset of contested probabilities changed")
                combined[:,cols[h]] = transformed @ half_g[h]
                rates.append(pair_accuracy(forecast,expected))
            metric(name,combined)
            diagnostics.setdefault(name,[]).append(torch.stack(rates).mean(0).cpu().numpy())
        used.append(ids)
    out = p/f"blind-ordinal-{split}-part{part}.npz"
    np.savez_compressed(out,query_ids=np.concatenate(used),max_invariance=np.array(max_invariance_error),
                        code_sha=np.array(sha(Path(__file__))),core_sha=np.array(sha(p/"blind_ordinal_transfer.py")),
                        **{k:np.concatenate(v) for k,v in rows.items()},
                        **{"accuracy_"+k:np.concatenate(v) for k,v in diagnostics.items()})
    print(json.dumps({"queries":sum(map(len,used)),"sha256":sha(out)}),flush=True)


def merge(split):
    shards = [np.load(p/f"blind-ordinal-{split}-part{i}.npz",allow_pickle=False) for i in range(SHARDS[split])]
    if any(x["code_sha"].item()!=sha(Path(__file__)) or x["core_sha"].item()!=sha(p/"blind_ordinal_transfer.py") for x in shards):
        raise ValueError("Different scoring revisions")
    meta = torch.load(p/f"gain-budget-{split}.pt",weights_only=True,map_location="cpu")
    label = meta["query_labels"].numpy()
    data = {k:np.concatenate([d[k] for d in shards]) for k in shards[0].files
            if k not in ("code_sha","core_sha","max_invariance")}
    if not np.array_equal(data["query_ids"],np.arange(len(label))):
        raise ValueError("Incomplete full unseen result")
    methods = ("semantic",)+MODES
    metrics = {k:(100*data[k].mean(0)).tolist() for k in methods}
    oracle_acc = {k:float(100*data["accuracy_"+k].mean()) for k in methods}
    out = p/f"blind-ordinal-{split}.npz"
    np.savez_compressed(out,labels=label,**data)
    report = {"split":split,"queries":len(label),"gallery":len(meta["gallery_ids"]),"seed":SEED,
              "metric_rows":metrics,"agreement_with_order_of_other_same_class_subjects_percent":oracle_acc,
              "blind_minus":{k:pair_contrast(data["blind"],data[k],label) for k in methods if k!="blind"},
              "max_within_span_perturbation_effect":max(float(s["max_invariance"]) for s in shards),
              "kd_sha256":sha(p/"kd_eval.py"),"core_sha256":sha(p/"blind_ordinal_transfer.py"),
              "views_sha256":sha(p/"lexical_views.py"),"scorer_sha256":sha(Path(__file__)),"archive_sha256":sha(out)}
    (p/f"blind-ordinal-{split}.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(metrics),flush=True)


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("split",choices=tuple(SHARDS))
    cli.add_argument("part",type=int)
    args = cli.parse_args()
    if args.part<0:
        merge(args.split)
    else:
        score(args.split,args.part)
