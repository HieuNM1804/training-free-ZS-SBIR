"""Gauge controls for the apparent negative relation between key norm and patch attention."""

import torch
from torch.nn import functional as F

PATHS = ("native","initial")
ROUTES = ("common","mean_axis","transverse","equal_norm","fixed_direction",
          "negative_norm","negative_centered","negative_shifted","cls_offset","cls_axis","non_cls")
KEYS = tuple(k+"_"+t for k in PATHS for t in ROUTES)
STATS = ("norm_corr","centered_norm_corr","shifted_norm_corr","axis_corr","axis_fraction",
         "cos_q_mean","cos_q_cls_offset","cls_corr","cls_fraction","translation_error","sum_error")


def centered(x):
    return x-x.mean(-1,keepdim=True)


def routes(q,key,scale):
    """q and key flatten all heads. Only compare signals within one image."""
    k = key[:,1:]
    mu = k.mean(1)
    delta = k-mu[:,None]
    shifted = delta-mu[:,None]
    offset = key[:,0]-mu
    def project(x,w):
        return centered((x @ w.unsqueeze(-1)).squeeze(-1))*scale
    def along(base):
        unit = F.normalize(base)
        return project(delta,(unit*q).sum(-1,keepdim=True)*unit)
    logit = project(delta,q)
    radial,cls = along(mu),along(offset)
    r = k.norm(dim=-1)
    d = delta.norm(dim=-1)
    r2 = shifted.norm(dim=-1)
    def matched(x):
        return F.normalize(centered(x),dim=-1)*logit.norm(dim=-1,keepdim=True)
    def cos(x):
        return F.cosine_similarity(centered(x),logit,dim=-1)
    def part(x):
        return (x*logit).sum(-1)/logit.square().sum(-1).clamp_min(1e-12)
    # Norm and direction interventions use the unshifted numerical origin only.
    same_norm = F.normalize(k,dim=-1)*r.mean(1,keepdim=True).unsqueeze(-1)
    same_direction = F.normalize(mu,dim=-1)[:,None]*r.unsqueeze(-1)
    signals = torch.stack((logit,radial,logit-radial,project(same_norm,q),project(same_direction,q),
                 matched(-r),matched(-d),matched(-r2),matched(project(delta,offset)),cls,logit-cls),1)
    error = (project(k,q).softmax(-1)-project(shifted,q).softmax(-1)).abs().amax(-1)
    interaction = k-same_norm-same_direction+same_direction.mean(1,keepdim=True)
    closure = (signals[:,0]-signals[:,3]-signals[:,4]-project(interaction,q)).abs().amax(-1)
    stats = torch.stack((cos(r),cos(d),cos(r2),cos(radial),part(radial),
              F.cosine_similarity(q,mu,dim=-1),F.cosine_similarity(q,offset,dim=-1),
              cos(project(delta,offset)),part(cls),error,closure),-1)
    return signals,stats


def project(reader,queries,actual,fixed):
    layer = reader.blocks[-1]
    a = layer.attn
    d,n,w = actual.shape
    h,c = a.num_heads,w//a.num_heads
    _,wk,wv = a.in_proj_weight.chunk(3)
    _,bk,_ = a.in_proj_bias.chunk(3)
    z = layer.ln_1(actual).transpose(0,1)
    key = F.linear(z,wk,bk)
    value = F.linear(z[:,1:],wv)
    outputs = [routes(q,key,c**-.5/h) for q in (queries[0],fixed[-1].expand_as(queries[0]))]
    scores = torch.cat([p[0] for p in outputs],1)
    stats = torch.stack([p[1] for p in outputs],1)
    y = scores.softmax(-1) @ value
    raw = F.linear(y,a.out_proj.weight)
    visual = reader.visual
    out = ((raw-raw.mean(-1,keepdim=True))*visual.ln_post.weight) @ visual.proj
    return F.normalize(out,dim=-1).transpose(0,1),stats
