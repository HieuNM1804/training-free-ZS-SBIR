"""Separate head-common and specialized patch routing with paired interventions."""

import torch
from torch.nn import functional as F

from tf_sbir.initial_query_controls import static

PATHS = ("native","initial")
VARIANTS = ("original","conditional","common","residual","other_head","swap_residual",
            "average_probability","shared_with_mass")
KEYS = tuple(k+"_"+t for k in PATHS for t in VARIANTS)
NAMES = ("common_energy","residual_energy","shared_cos","residual_cos","shared_logit_norm",
         "pair_cos","shared_hidden_norm_cos","shared_value_norm_cos","shared_key_norm_cos")


def maps(logits):
    mass = logits.softmax(-1)[...,1:].sum(-1,keepdim=True)
    L = logits[...,1:]
    L = L-L.mean(-1,keepdim=True)
    shared = L.mean(-2,keepdim=True)
    residual = L-shared
    same = L.softmax(-1)
    shared_att = shared.softmax(-1).expand_as(L)
    h = L.shape[-2]
    variants = (mass*same,same,shared_att,residual.softmax(-1),same.roll(h//2,-2),
                (shared+residual.flip(0)).softmax(-1),same.mean(-2,keepdim=True).expand_as(L),mass*shared_att)
    return torch.stack(variants,1).flatten(0,1),shared.squeeze(-2),residual


def describe(common,residual,seq,key,value):
    c,r = common.square().sum(-1),residual.square().sum(-1).mean(-1)
    z = F.normalize(common,dim=-1)
    cs = (z*z.flip(0)).sum(-1)
    cr = F.cosine_similarity(residual.flatten(-2),residual.flip(0).flatten(-2),dim=-1)
    unit = F.normalize(common.unsqueeze(-2)+residual,dim=-1)
    h = unit.shape[-2]
    pair = (unit.sum(-2).square().sum(-1)-h)/(h*(h-1))
    def corr(norm):
        vec = F.normalize(norm-norm.mean(-1,keepdim=True),dim=-1)
        return (z*vec).sum(-1)
    hidden = corr(seq[1:].transpose(0,1).norm(dim=-1))
    keys = corr(key[:,:,1:].square().sum((1,3)).sqrt())
    values = corr(value.square().sum((1,3)).sqrt())
    return torch.stack((c,r,cs,cr,c.sqrt(),pair,hidden,values,keys),dim=-1).transpose(0,1)


def project(reader,queries,actual,fixed):
    layer = reader.blocks[-1]
    a = layer.attn
    d,n,w = actual.shape
    h,c = a.num_heads,w//a.num_heads
    _,wk,wv = a.in_proj_weight.chunk(3)
    _,bk,_ = a.in_proj_bias.chunk(3)
    z = layer.ln_1(actual).transpose(0,1)
    key = F.linear(z,wk,bk).reshape(n,d,h,c).transpose(1,2)
    value = F.linear(z[:,1:],wv).reshape(n,d-1,h,c).transpose(1,2)
    q = torch.stack((queries[0],fixed[-1].expand_as(queries[0])))
    logits = (q.view(2,n,h,1,c) @ key.transpose(2,3)).squeeze(-2)*(c**-.5)
    att,common,residual = maps(logits)
    stats = describe(common,residual,actual,key,value)
    y = (att[...,None,:] @ value).squeeze(-2).flatten(2)
    raw = F.linear(y,a.out_proj.weight)
    visual = reader.visual
    out = ((raw-raw.mean(-1,keepdim=True))*visual.ln_post.weight) @ visual.proj
    return F.normalize(out,dim=-1),stats
