"""A last-block query intervention on the target-side word distribution of a frozen CLIP."""

import torch
from torch.nn import functional as F

from tf_sbir.successive_patch_writes import messages, finish


def route(layer, observed, alternative):
    # All value and key vectors, including CLS, are identical in the two conditions.
    # The altered query is computed using only the counterfactual CLS state.
    s = layer.ln_1(observed).transpose(0,1)
    n,d,width = s.shape
    a = layer.attn
    c,h = width//a.num_heads,a.num_heads
    qw,kw,vw = a.in_proj_weight.chunk(3)
    qb,kb,vb = a.in_proj_bias.chunk(3)
    query = F.linear(torch.stack((s[:,0],layer.ln_1(alternative))),qw,qb).reshape(2,n,h,1,c)
    key = F.linear(s,kw,kb).reshape(n,d,h,c).transpose(1,2)
    value = F.linear(s,vw).reshape(n,d,h,c).transpose(1,2)
    att = ((query @ key.transpose(2,3))*(c**-.5)).softmax(-1)
    own = (att[...,:1] @ value[:,:,:1]).squeeze(-2).flatten(2)
    patch = (att[...,1:] @ value[:,:,1:]).squeeze(-2).flatten(2)
    carrier = observed[0] + a.out_proj(own+vb)
    message = F.linear(patch,a.out_proj.weight)
    # Control: preserve the original total attention to patches in each head.
    mass = att[...,1:].sum(-1)
    location = patch[1].reshape(n,h,c) * (mass[0]/mass[1].clamp_min(1e-20))
    location = F.linear(location.flatten(1),a.out_proj.weight)
    return ((carrier[0],message[0]),(carrier[1],message[1]),(carrier[0],location))


def trace(reader,pixels):
    visual = reader.visual
    x = visual.conv1(pixels).flatten(2).transpose(1,2)
    x = torch.cat((visual.class_embedding.expand(len(x),1,-1),x),1)
    seq = visual.ln_pre(x+visual.positional_embedding).transpose(0,1)
    for layer in reader.blocks[:-2]:
        seq=layer(seq)
    first,last=reader.blocks[-2:]
    actual = first(seq)
    alternative = finish(first,messages(first,seq[0],seq[1:])[0])
    return route(last,actual,alternative)
