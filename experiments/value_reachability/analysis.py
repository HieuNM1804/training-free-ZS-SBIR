"""Diagnostic summaries; labels and source identities are never an inference rule."""
import torch


def grouped(values,labels,source_ids,mask):
    values=values[mask].double();labels=labels[mask];source_ids=source_ids[mask]
    if not len(values):return dict(count=0,mean=None,class_macro=None,source_macro=None)
    classes=torch.stack([values[labels==c].mean() for c in labels.unique()])
    sources=torch.stack([values[source_ids==c].mean() for c in source_ids.unique()])
    return dict(count=len(values),mean=float(values.mean()),class_macro=float(classes.mean()),
        source_macro=float(sources.mean()),class_count=len(classes),source_count=len(sources),
        positive_fraction=float((values>0).double().mean()))


def posterior(features,text):
    from torch.nn.functional import normalize
    values,ids=(normalize(features.double(),dim=-1)@text.double().T).topk(8,-1)
    weights=(100*values).softmax(-1)
    dense=torch.zeros(len(features),len(text),dtype=torch.float64,device=features.device).scatter_(1,ids,weights)
    return dense,ids,weights


def sibling_summary(ids,source_ids):
    eligible=[];mixed=[];pairs=0;different=0
    for sid in source_ids.unique():
        predictions=ids[source_ids==sid,0];n=len(predictions)
        if n<2:continue
        eligible.append(int(sid));mixed.append(predictions.unique().numel()>1)
        pairs+=n*(n-1)//2
        different+=int((predictions[:,None]!=predictions[None,:]).triu(1).sum())
    return dict(source_groups_with_multiple_sketches=len(eligible),mixed_top1_groups=sum(mixed),
        sibling_pairs=pairs,different_top1_pairs=different,disagreement_fraction=different/pairs if pairs else None)
