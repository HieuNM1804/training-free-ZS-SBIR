"""Decompose the log overlap into a linear query, photo competition and word alternatives."""

import math

import torch
from torch.nn import functional as F


TERMS=("linear","competition","alternatives")


def split(p,y):
    # A row-dependent additive logit shift is immaterial. Use probabilities
    # from the real readouts and a uniform reference on the fixed dictionary.
    q=F.normalize(p.double(),p=1,dim=1)
    g=F.normalize(y.double(),p=1,dim=1)
    logp=g.clamp_min(1e-300).log()
    logmean=logp.mean(1)[None]
    expected=q@logp.T
    linear=expected-logmean
    cost=logmean+math.log(g.size(1))
    overlap=q@g.T
    alternate=overlap.clamp_min(1e-300).log()-expected
    return linear,cost,alternate,overlap


def verify(p,y,linear,cost,alternate,overlap):
    q=F.normalize(p.double(),p=1,dim=1)
    g=F.normalize(y.double(),p=1,dim=1)
    a=q[:4,None]
    b=g[None,:16]
    joint=F.normalize(a*b,p=1,dim=2,eps=1e-300)
    log=lambda v:v.clamp_min(1e-300).log()
    divergence=(a*(log(a)-log(joint))).sum(2)
    total=linear+cost+alternate
    return torch.stack([(divergence-alternate[:4,:16]).abs().max(),
                        (total-(log(overlap)+math.log(g.shape[1]))).abs().max(),
                        (-alternate.min()).clamp_min(0),cost.max().clamp_min(0)])


def coalitions(geom,parts):
    # Diagnostic orderings only. Keep the sign of the real geometry term
    # everywhere, including ties and negative similarities.
    for mask in range(8):
        if mask==0:
            yield mask,geom.double()
            continue
        gain=sum(v for i,v in enumerate(parts) if mask&(1<<i))
        yield mask,geom.double()*gain.exp()
