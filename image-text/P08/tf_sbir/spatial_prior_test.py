"""Separate fixed location shifts from residual evidence of individual images."""

import torch
from torch.nn import functional as F

from tf_sbir.paired_patch_support import unit
from tf_sbir.static_patch_read import pool
from tf_sbir.static_spatial_bias import membership

KEYS = ("native","static","radial","within","radial_prior","radial_residual",
        "spatial_prior","spatial_residual","radial_prior_within","radial_residual_within")
STATS = ("radius_native","radius_static","radial_change","radial_centered","spatial_change",
         "spatial_centered","cosine_radial_prior","cosine_spatial_prior")


def logits(reader,pixels,bank):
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
    return z[:,1:],detail,torch.stack((native,initial))


def differences(x,g):
    mass = x.softmax(-1) @ g
    ratio = (mass[1].log()-mass[0].log()) @ g.T
    diff = x[1]-x[0]
    delta = torch.stack((ratio,diff))
    return delta-delta.mean(-1,keepdim=True)


def replace(x,g,center):
    ring,full = differences(x,g)
    dr,df = center
    a,b = x
    variants = torch.stack((a,b,a+ring,b-ring,a+dr,a+ring-dr,a+df,a+full-df,b-ring+dr,b-dr))
    dist = variants.softmax(-1)
    mass = dist @ g
    error = torch.stack([(mass[i]-mass[j]).abs().max() for i,j in ((0,3),(1,2),(4,8),(5,9))]).max()
    side = int(x.shape[-1]**.5)
    radius = (torch.arange(side,device=x.device)-((side-1)/2)).square()
    radius = (radius[:,None]+radius[None]).flatten().sqrt()
    moments = torch.stack(((dist[0]*radius).sum(-1),(dist[1]*radius).sum(-1),
                  ring.square().mean(-1),(ring-dr).square().mean(-1),
                  full.square().mean(-1),(full-df).square().mean(-1),
                  F.cosine_similarity(ring,dr,dim=-1),F.cosine_similarity(full,df,dim=-1)),-1)
    return dist,moments.mean(1),error


def compare(reader,pixels,bank,g,center):
    z,detail,x = logits(reader,pixels,bank)
    weights,moments,err = replace(x,g,center)
    spatial = unit(torch.cat((detail[None],weights.mean(2)))).transpose(0,1)
    return pool(reader,z,weights),spatial,err,moments
