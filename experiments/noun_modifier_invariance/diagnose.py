"""Measure whether public language variations align with actual same-class image differences."""
import hashlib
import json
import re

import numpy as np
import torch

from make_bank import HERE, ROOT, sha


def exact_head_ids(split, words):
    names = json.loads((ROOT/"sketchy/classes.json").read_text())[split]
    key = lambda s: re.sub("[^a-z0-9]", "", s.lower())
    coarse = {key(w):i for i,w in enumerate(words[:601])}
    return torch.tensor([coarse.get(key(n), -1) for n in names])


def head_alignment(v, w, head, basis):
    x = v - (v @ head)[:,None] * head
    y = w - (w @ head)[:,None] * head
    vx = x.norm(dim=1)
    vy = y.norm(dim=1)
    keep = (vx > 1e-9) & (vy > 1e-9)
    px = v @ basis.T
    py = w @ basis.T
    xenergy = px.square().sum(1) / vx.square().clamp_min(1e-30)
    yenergy = py.square().sum(1) / vy.square().clamp_min(1e-30)
    cross = (px*py).sum(1)
    return torch.stack((xenergy,yenergy,cross),1), keep


def summarize(values, labels):
    raw = values.numpy()
    labs = labels.numpy()
    ok = np.isfinite(raw)
    if not ok.any():
        return None
    raw,labs=raw[ok],labs[ok]
    classes=np.unique(labs)
    size=np.array([(labs==c).sum() for c in classes])
    sums=np.array([raw[labs==c].sum() for c in classes])
    pick=np.random.default_rng(173).integers(len(classes),size=(5000,len(classes)))
    draws=sums[pick].sum(1)/size[pick].sum(1)
    return dict(queries=len(raw),classes=len(classes),mean=float(raw.mean()),class_macro=float((sums/size).mean()),
                cluster_CI95=np.quantile(draws,[.025,.975]).tolist())


def audit(split, words, bank, u, z, labels):
    folder=ROOT/"visual-instance-evidence-v1"
    f=folder/(split+"-evidence.pt")
    assert sha(f)==json.loads((folder/(split+".json")).read_text())["evidence_sha256"]
    archive=torch.load(f,map_location="cpu",weights_only=True)
    previous=ROOT/"residual-lexical-expansion-v1"
    source=previous/(split+"-evidence.pt")
    assert sha(source)==json.loads((previous/(split+".json")).read_text())["evidence_sha256"]
    donors=torch.load(source,map_location="cpu",weights_only=True)["diagnostic"]["donors"]
    idx=archive["indices"]
    assert idx.equal(archive["donors"]["original"]) and labels[idx].equal(archive["labels"])
    inverse={j:i for i,j in enumerate(idx.tolist())}
    def local_ids(name):
        return torch.tensor([inverse.get(j,-1) for j in archive["donors"][name].tolist()])
    same=local_ids("other_same_class")
    different=local_ids("wrong_matched_text")
    photo=donors["paired"] if "paired" in donors else donors["same_class"]
    coarse=exact_head_ids(split,words)[labels[idx]]
    valid=(coarse>=0)&(bank["rank"].cpu()[coarse.clamp_min(0)]>0)&(same>=0)&(different>=0)
    kind=("modifier","foreign","rotated")
    samples={}
    for condition,other in (("within",same),("between",different)):
        rows=torch.where(valid)[0]
        a=u[idx[rows]]-u[idx[other[rows]]]
        b=z[photo[rows]]-z[photo[other[rows]]]
        total=(a*b).sum(1).cpu()
        values={k:torch.full((len(rows),3),float("nan"),dtype=torch.float64) for k in kind}
        for c in coarse[rows].unique().tolist():
            group=(coarse[rows]==c).nonzero().flatten()
            for k in kind:
                basis=bank[k][bank["owner"]==c]
                profile,keep=head_alignment(a[group],b[group],bank["heads"][c],basis)
                values[k][group[keep.cpu()]]=profile[keep].cpu()
        samples[condition]=dict(rows=rows,head=coarse[rows],label=labels[idx[rows]],total=total,profiles=values)
    within=samples["within"]
    between=samples["between"]
    assert within["rows"].equal(between["rows"])
    labs=within["label"]
    report=dict(eligible_queries=len(labs),covered_classes=len(labs.unique()),paired_photo="paired" in donors,
                diagnostic_only=True,source_sha256=sha(f),overlap_with_studied_splits=True,planes={})
    for k in kind:
        inside=within["profiles"][k]
        outside=between["profiles"][k]
        report["planes"][k]=dict(
            sketch_within=summarize(inside[:,0],labs), sketch_between=summarize(outside[:,0],labs),
            rgb_within=summarize(inside[:,1],labs), rgb_between=summarize(outside[:,1],labs),
            sketch_within_minus_between=summarize(inside[:,0]-outside[:,0],labs),
            rgb_within_minus_between=summarize(inside[:,1]-outside[:,1],labs))
        if "paired" in donors:
            floor=(inside[:,2].sign()+1)/2
            remaining=((within["total"]-inside[:,2]).sign()+1)/2
            report["planes"][k].update(instance_assignment_inside=summarize(floor,labs),
                                      instance_assignment_after_removal=summarize(remaining,labs))
    for k in ("foreign","rotated"):
        key="alignment_excess_over_"+k
        report[key]={}
        for j,domain in enumerate(("sketch","rgb")):
            diff=within["profiles"]["modifier"][:,j]-within["profiles"][k][:,j]
            between_diff=between["profiles"]["modifier"][:,j]-between["profiles"][k][:,j]
            report[key][domain+"_within"]=summarize(diff,labs)
            report[key][domain+"_within_minus_between"]=summarize(diff-between_diff,labs)
    if "paired" in donors:
        report["original_instance_assignment"]=summarize((within["total"].sign()+1)/2,labs)
    return report,samples
