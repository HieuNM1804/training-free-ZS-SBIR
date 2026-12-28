"""Analytic moments of within-patch contrast, for after-scoring stratification only."""

import torch
from torch.nn import functional as F


COLUMNS = ("x","y","eccentricity","spread","rms_radius","concentration","contrast","flat")


def measure(x,patch=32):
    n,channels,h,w = x.shape
    if h!=w or h%patch:
        raise ValueError("Expected a square image with whole patches")
    side = h//patch
    blocks = F.unfold(x,patch,stride=patch).reshape(n,channels,-1,side**2)
    contrast = blocks.var(2,correction=0).mean(1).sqrt().double()
    total = contrast.sum(1,keepdim=True)
    p = torch.where(total>0,contrast/total.clamp_min(1e-20),torch.full_like(contrast,1/side**2))
    axis = torch.arange(side,device=x.device,dtype=torch.float64)-(side-1)/2
    grid = torch.cartesian_prod(axis,axis)
    mu = p @ grid
    dist = (grid-mu[:,None,:]).square().sum(-1)
    spread = (p*dist).sum(-1)
    radius = p @ grid.square().sum(1)
    effective = p.square().sum(1).reciprocal()
    return torch.stack((mu[:,1],mu[:,0],mu.norm(dim=1),spread.sqrt(),radius.sqrt(),
                        effective,total[:,0],(total[:,0]==0).double()),1)
