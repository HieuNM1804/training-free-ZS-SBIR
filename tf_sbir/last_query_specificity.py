"""Separate the mean CLS query shift on fixed seen references from image-specific feedback."""

import torch
from torch.nn import functional as F

from tf_sbir.successive_patch_writes import messages,finish


KEYS = ("native","query","shift","individual","opposite","fixed","fixed_off","skip","uniform")
STATS = ("distance_on","distance_off","dot_shift","shift_sq","residual_sq",
         "displacement_sq","angle_native","angle_off","radial_share","away_from_mean")


def trace(reader,pixels):
    visual = reader.visual
    x = visual.conv1(pixels).flatten(2).transpose(1,2)
    x = torch.cat((visual.class_embedding.expand(len(x),1,-1),x),1)
    seq = visual.ln_pre(x+visual.positional_embedding).transpose(0,1)
    for layer in reader.blocks[:-2]:
        seq = layer(seq)
    first,last = reader.blocks[-2:]
    actual = first(seq)
    other = finish(first,messages(first,seq[0],seq[1:])[0])
    w = last.attn.in_proj_weight.chunk(3)[0]
    b = last.attn.in_proj_bias.chunk(3)[0]
    cls = torch.stack((actual[0],other,seq[0]))
    return F.linear(last.ln_1(cls),w,b),actual


def probes(query,center):
    on, off, skip = query
    a, b = center
    change = off-on
    delta = b-a
    unique = change-delta
    r = on-a
    r1 = off-b
    unit = F.normalize(r)
    radial = (unique*unit).sum(1)
    data = torch.stack([r.norm(dim=1), r1.norm(dim=1), (change*delta).sum(1),
        torch.ones_like(radial)*delta.square().sum(), unique.square().sum(1),
        change.square().sum(1),F.cosine_similarity(on,a[None]),F.cosine_similarity(off,b[None]),
        radial.square()/unique.square().sum(1).clamp_min(1e-12), radial],1)
    values = torch.stack((on,off,on+delta,on+unique,on+delta-unique,
                          a.expand_as(on),b.expand_as(on),skip,torch.zeros_like(on)))
    return values,data


def project(reader,q,actual):
    layer = reader.blocks[-1]
    a = layer.attn
    d,n,w = actual.shape
    h,c = a.num_heads,w//a.num_heads
    _,wk,wv = a.in_proj_weight.chunk(3)
    _,bk,_ = a.in_proj_bias.chunk(3)
    x = layer.ln_1(actual).transpose(0,1)
    k = F.linear(x,wk,bk).reshape(n,d,h,c).transpose(1,2)
    value = F.linear(x[:,1:],wv).reshape(n,d-1,h,c).transpose(1,2)
    query = q.reshape(len(q),n,h,1,c)
    p = ((query @ k.transpose(2,3))*(c**-.5)).softmax(-1)
    y = (p[...,1:] @ value).squeeze(-2).flatten(2)
    raw = F.linear(y,a.out_proj.weight)
    visual = reader.visual
    out = ((raw-raw.mean(-1,keepdim=True))*visual.ln_post.weight) @ visual.proj
    return F.normalize(out,dim=-1)
