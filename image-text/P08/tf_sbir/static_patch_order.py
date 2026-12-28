"""Hold patch order or the full distribution of weights constant, without touching value vectors."""

import torch
from torch.nn import functional as F

from tf_sbir.static_patch_read import pool

KEYS = ("native","static","new_order","new_profile","new_unit","new_scale")
STATS = ("logit_cosine","rank_correlation","top_agreement","native_scale","static_scale",
         "native_entropy","static_entropy","tv_order","tv_profile","tv_total")


def reassign(logits,order):
    weights = logits.sort(-1).values
    return torch.empty_like(weights).scatter(-1,order,weights)


def variants(x,y):
    # All comparisons are conditional on patch attention. No CLS key is permitted here.
    s,t = (z.argsort(dim=-1,stable=True) for z in (x,y))
    a,b = (z-z.mean(-1,keepdim=True) for z in (x,y))
    r,u = (z.norm(dim=-1,keepdim=True) for z in (a,b))
    z = torch.stack((x,y,reassign(x,t),reassign(y,s),F.normalize(b,dim=-1)*r,F.normalize(a,dim=-1)*u))
    v = z.softmax(-1)
    def tv(i,j):
        return .5*(v[i]-v[j]).abs().sum(-1)
    def entropy(i):
        return -(v[i]*z[i].log_softmax(-1)).sum(-1)
    idx = torch.arange(x.shape[-1],device=x.device).to(x.dtype)
    rank = idx-idx.mean()
    rx,ry = (torch.empty_like(x).scatter(-1,k,rank.expand_as(x)) for k in (s,t))
    stats = torch.stack((F.cosine_similarity(a,b,dim=-1),F.cosine_similarity(rx,ry,dim=-1),
           (s[...,-1]==t[...,-1]).to(x.dtype),x.std(-1,correction=0),y.std(-1,correction=0),
           entropy(0),entropy(1),tv(0,2),tv(0,3),tv(0,1)),-1).mean(-2)
    return v,stats


def compare(reader,seq,bank):
    layer = reader.blocks[-1]
    att = layer.attn
    wq,wk,_ = att.in_proj_weight.chunk(3)
    bq,bk,_ = att.in_proj_bias.chunk(3)
    d,n,w = seq.shape
    h,c = att.num_heads,w//att.num_heads
    z = layer.ln_1(seq).transpose(0,1)
    q = F.linear(z[:,0],wq,bq).reshape(n,h,1,c)
    k = F.linear(z[:,1:],wk,bk).reshape(n,d-1,h,c).transpose(1,2)
    x = (q @ k.transpose(-2,-1)).squeeze(-2)*(c**-.5)
    y = F.linear(z[:,1:],bank).transpose(1,2)
    weights,stats = variants(x,y)
    return pool(reader,z[:,1:],weights),stats
