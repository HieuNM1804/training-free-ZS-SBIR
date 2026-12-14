"""Isolating learned constants in the last CLS-to-patch read. No test-set statistics."""

import torch
from torch.nn import functional as F

CUBE = ("zero","token","offset","offset_token","bias","bias_token","affine","initial")
CONTROLS = ("native","withheld","opposite","permuted","permuted_scale","reassigned","mass_only","location_only")
KEYS = CUBE+CONTROLS
NAMES = ("patch_mass","patch_rms","patch_entropy","cosine_initial","same_peak","tv_initial")


def static(reader):
    """Terms from Q bias, LN offset and normalized initial CLS, respectively."""
    visual = reader.visual
    last = reader.blocks[-1]
    w = last.attn.in_proj_weight.chunk(3)[0]
    b = last.attn.in_proj_bias.chunk(3)[0]
    token = visual.ln_pre(visual.class_embedding+visual.positional_embedding[0])
    h = last.ln_1(token)
    offset = F.linear(last.ln_1.bias,w)
    residual = F.linear(h-last.ln_1.bias,w)
    q = torch.stack((torch.zeros_like(b),residual,offset,offset+residual,
                     b,b+residual,b+offset,F.linear(h,w,b)))
    return q


def matched(source,target):
    """Match patch logit variance and total attention including the effect of the self key."""
    y = source[...,1:]
    z = target[...,1:]
    y = y-y.mean(-1,keepdim=True)
    z = z-z.mean(-1,keepdim=True)
    y = y*(z.norm(dim=-1,keepdim=True)/y.norm(dim=-1,keepdim=True).clamp_min(1e-12))
    p = target.softmax(-1)
    return torch.cat((p[...,:1],p[...,1:].sum(-1,keepdim=True)*y.softmax(-1)),-1)


def weights(key,queries,fixed):
    # key shape (images, heads, tokens, channels), preserve the actual self key.
    n,h,_,c = key.shape
    base = fixed[:,None].expand(-1,n,-1)
    shuffled = base[-1].reshape(n,h,c).roll(c//2,-1).reshape(n,h*c)
    bank = torch.cat((base,queries[:2],-base[-1:],shuffled[None]))
    logits = (bank.view(len(bank),n,h,1,c) @ key.transpose(2,3)).squeeze(-2)*(c**-.5)
    a = logits.softmax(-1)
    idx = CUBE.index("initial")
    ref = a[idx]
    perm = matched(logits[-1],logits[idx])
    mass = ref[...,1:].sum(-1,keepdim=True)
    uniform = a[0]
    locations = logits[idx,...,1:].softmax(-1)
    flat = torch.cat((ref[...,:1],mass.expand_as(locations)/locations.shape[-1]),-1)
    moved = torch.cat((ref[...,:1],ref[...,1:].roll(locations.shape[-1]//2,-1)),-1)
    spatial = torch.cat((uniform[...,:1],locations*uniform[...,1:].sum(-1,keepdim=True)),-1)
    full = torch.cat((a,torch.stack((perm,moved,flat,spatial))))
    # Diagnostics conditional on attending to a patch. Work in logit space to avoid tiny masses.
    l = logits[...,1:]
    l = l-l.mean(-1,keepdim=True)
    std = l.square().mean(-1).sqrt()
    p = l.softmax(-1)
    mx = l.argmax(-1)
    stats = torch.stack((a[...,1:].sum(-1),std,-(p*l.log_softmax(-1)).sum(-1),
                         F.cosine_similarity(l,l[idx:idx+1],dim=-1),(mx==mx[idx]).float(),
                         .5*(p-p[idx]).abs().sum(-1)),dim=-1)
    return full,stats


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
    att,stats = weights(key,queries,fixed)
    y = (att[...,None,1:] @ value).squeeze(-2).flatten(2)
    raw = F.linear(y,a.out_proj.weight)
    visual = reader.visual
    out = ((raw-raw.mean(-1,keepdim=True))*visual.ln_post.weight) @ visual.proj
    return F.normalize(out,dim=-1),stats
