"""How does the last CLS patch read change if the preceding one is withheld?"""

import torch
from torch.nn import functional as F

from tf_sbir.successive_patch_writes import messages, finish


KEYS = ("response", "mass", "positions", "observed", "withheld", "original")


def split_weights(off, on):
    """Separate head-wise attention mass and the conditional distribution over patches."""
    off_mass, on_mass = off.sum(-1, keepdim=True), on.sum(-1, keepdim=True)
    off_loc = off / off_mass.clamp_min(torch.finfo(off.dtype).tiny)
    on_loc = on / on_mass.clamp_min(torch.finfo(on.dtype).tiny)
    return ((off_mass-on_mass)*(off_loc+on_loc)/2,
            (off_mass+on_mass)*(off_loc-on_loc)/2)


def read(last, cls, patches):
    """Same patch keys and values. Each CLS state has its own query and self key."""
    d, n, width = patches.shape
    a = last.attn
    h = a.num_heads
    c = width // h
    wq, wk, wv = a.in_proj_weight.chunk(3)
    bq, bk, _ = a.in_proj_bias.chunk(3)
    q = last.ln_1(cls)
    z = last.ln_1(patches).transpose(0,1)
    query = F.linear(q,wq,bq).reshape(2,n,h,c)
    self_key = F.linear(q,wk,bk).reshape(2,n,h,c)
    k = F.linear(z,wk,bk).reshape(n,d,h,c).transpose(1,2)
    value = F.linear(z,wv).reshape(n,d,h,c).transpose(1,2)
    dot = (query[...,None,:] @ k.transpose(2,3)).squeeze(-2)
    self_dot = (query*self_key).sum(-1,keepdim=True)
    off, on = (torch.cat((self_dot,dot),-1)*(c**-.5)).softmax(-1)[...,1:]
    mass, positions = split_weights(off,on)
    p = torch.stack((off-on,mass,positions,on,off))
    v = (p.unsqueeze(-2) @ value).squeeze(-2).flatten(2)
    return F.linear(v,a.out_proj.weight), (off-on-mass-positions).abs().max()


def forward(reader, pixels):
    visual = reader.visual
    x = visual.conv1(pixels).flatten(2).transpose(1,2)
    x = torch.cat((visual.class_embedding.expand(len(x),1,-1), x), 1)
    seq = visual.ln_pre(x+visual.positional_embedding).transpose(0,1)
    for layer in reader.blocks[:-2]:
        seq = layer(seq)
    first, last = reader.blocks[-2:]
    after = first(seq)
    cls = finish(first, messages(first,seq[0],seq[1:])[[0,2]])
    z, error = read(last,cls,after[1:])
    linear = ((z-z.mean(-1,keepdim=True))*visual.ln_post.weight) @ visual.proj
    raw = z[3] @ visual.proj
    dirs = F.normalize(torch.cat((linear,raw[None])),dim=2)
    scale = z.norm(dim=2).T
    return dict(zip(KEYS, dirs.unbind(0), strict=True)), scale, error
