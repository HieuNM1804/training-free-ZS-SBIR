"""Algebraic controls, not a proposed probability model."""
import torch

def read(features,original,public,sketch):
    old=(100*features@original.T)
    whole=(100*features@public.T)
    p=old.softmax(-1);expanded=whole.softmax(-1)
    extra=(whole[...,len(original):]-old.logsumexp(-1,keepdim=True)).exp()
    numerator=torch.cat((p,extra),-1)
    assert torch.isfinite(numerator).all()
    out=dict(native=p,normalizer=expanded[...,:len(original)],numerator=numerator,expanded=expanded)
    if sketch:out={n:v.mean(1) for n,v in out.items()}
    return out,dict(max_coefficient=float(numerator.max()),max_row_mass=float(numerator.sum(-1).max()))
