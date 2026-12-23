import torch as t
from .pooling import neighbors,prepare

def pool(x,rule):
    if rule=='mean':return x.mean(-1)
    if rule=='maxout':return (x.sum(-1)-x.max(-1).values)/(x.shape[-1]-1)
    if rule=='random':return x[...,1:].mean(-1)
    assert rule=='pair'
    k=x.shape[-1]
    return ((x.sum(-1).square()-x.square().sum(-1)).clamp_min(0)/(k*(k-1))).sqrt()

def update(base,idx,rule,steps):
    x=base
    if rule=='random':
        order=t.rand(idx.shape,generator=t.Generator().manual_seed(42)).argsort(1)
        idx=idx.gather(1,order.to(idx.device))
    for _ in range(steps):x=.5*(base+pool(x[:,idx],rule))
    return x
