"""Separate changes across radial shells from changes within each shell in the final read."""

import torch
from torch.nn import functional as F

from tf_sbir.static_patch_read import filters,pool
from tf_sbir.paired_patch_support import unit

KEYS = ("native","static","radial","within","permuted_radial","permuted_within")
STATS = ("detail","native","static","radial","within","permuted_radial","permuted_within")


def membership(device,side=7):
    p = torch.arange(side)-(side-1)/2
    squared = (p.square()[:,None]+p.square()[None]).flatten()
    groups = squared.unique(return_inverse=True)[1]
    random = groups[torch.randperm(side**2,generator=torch.Generator().manual_seed(42))]
    return torch.stack([F.one_hot(i) for i in (groups,random)]).float().to(device)


def swap(weights,matrix):
    mass = weights @ matrix
    per_site = mass @ matrix.T
    conditional = weights/per_site.clamp_min(torch.finfo(weights.dtype).tiny)
    new_mass = conditional*per_site.flip(0)
    return new_mass,mass


def compare(reader,pixels,bank,groups):
    visual = reader.visual
    patch = visual.conv1(pixels).flatten(2).transpose(1,2)
    blocks = F.unfold(pixels,visual.conv1.kernel_size,stride=visual.conv1.stride)
    detail = blocks.reshape(len(patch),3,-1,patch.shape[1]).var(2,correction=0).mean(1).sqrt()
    x = torch.cat((visual.class_embedding.expand(len(patch),1,-1),patch),1)
    seq = visual.ln_pre(x+visual.positional_embedding).transpose(0,1)
    for b in reader.blocks[:-1]:
        seq=b(seq)
    layer = reader.blocks[-1]
    att = layer.attn
    wq,wk,_ = att.in_proj_weight.chunk(3)
    bq,bk,_ = att.in_proj_bias.chunk(3)
    d,n,w = seq.shape
    h,c = att.num_heads,w//att.num_heads
    z = layer.ln_1(seq).transpose(0,1)
    q = F.linear(z[:,0],wq,bq).reshape(n,h,1,c)
    k = F.linear(z[:,1:],wk,bk).reshape(n,d-1,h,c).transpose(1,2)
    native = (q @ k.transpose(-2,-1)).squeeze(-2)*(c**-.5)
    initial = F.linear(z[:,1:],bank).transpose(1,2)
    base = torch.stack((native,initial)).softmax(-1)
    maps = [base]
    errors = []
    for g in groups:
        new,agg = swap(base,g)
        errors.append((new @ g-agg.flip(0)).abs().max())
        maps.append(new)
    full = torch.cat(maps)
    err = torch.stack(errors+[(full.sum(-1)-1).abs().max()]).max()
    spatial = unit(torch.cat((detail[None],full.mean(2)))).transpose(0,1)
    return pool(reader,z[:,1:],full),spatial,err
