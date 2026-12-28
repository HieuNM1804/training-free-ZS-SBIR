"""Separate patch mass, within-head logit scale and location preference in a CLS query change."""

import itertools

import torch
from torch.nn import functional as F

from tf_sbir.successive_patch_writes import messages, finish


MASKS = tuple(itertools.product((0,1),repeat=3))
COLUMNS = ("mass_on","mass_off","scale_on","scale_off","entropy_on","entropy_off",
           "changed_peak","direction_cosine","squared_scale_change","squared_direction_change",
           "same_position_on","same_position_off","early_overlap_on","early_overlap_off")


def factor(patch, own):
    """The first state is original, the second has only the last CLS query changed."""
    joint = torch.cat((own,patch),-1).softmax(-1)[...,1:]
    mass = joint.sum(-1,keepdim=True)
    z = patch - patch.mean(-1,keepdim=True)
    scale = z.square().mean(-1,keepdim=True).sqrt()
    # A flat row has zero scale. Use the other direction for interpolation at this boundary.
    unit = z / scale.clamp_min(torch.finfo(z.dtype).tiny)
    unit = torch.where(scale>0,unit,unit.flip(0))
    maps = torch.stack([mass[m] * (scale[s]*unit[r]).softmax(-1) for m,s,r in MASKS])
    err = (maps[[0,-1]]-joint).abs().max()
    return maps, mass, scale, unit, err


def diagnostic(patch, mass, scale, unit, early):
    p = patch.softmax(-1)
    ent = -torch.special.xlogy(p,p).sum(-1)
    count = patch.size(-1)
    average = p.mean(2)
    peak = p.argmax(-1)
    ang = (unit[0]*unit[1]).mean(-1)
    size = scale.squeeze(-1)
    # Orthogonal decomposition of the centered before-after logit displacement.
    dscale = ((size[0]-size[1])**2) * ((unit.mean(0)**2).mean(-1))
    dangle = (size.mean(0)**2) * ((unit[0]-unit[1])**2).mean(-1)
    shift = patch[0]-patch[1]
    total = ((shift-shift.mean(-1,keepdim=True))**2).mean(-1)
    err = ((total-dscale-dangle).abs() / (total+1.)).max()
    first = F.normalize(early.mean(1),p=1,dim=-1)
    per_head = (*mass.squeeze(-1).unbind(0),*size.unbind(0),*ent.unbind(0),
                (peak[0]!=peak[1]).float(),ang,dscale,dangle)
    agreement = count * (first[None]*average).sum(-1)
    cosine = F.cosine_similarity(first[None]-1/count,average-1/count,dim=-1)
    stats = torch.stack([*[v.mean(1) for v in per_head],*agreement.unbind(0),*cosine.unbind(0)],1)
    return stats,err


def weights(first, seq):
    x = first.ln_1(seq).transpose(0,1)
    a = first.attn
    h = a.num_heads
    c = x.shape[-1]//h
    qw,kw,_ = a.in_proj_weight.chunk(3)
    qb,kb,_ = a.in_proj_bias.chunk(3)
    q = F.linear(x[:,0],qw,qb).reshape(len(x),h,1,c)
    k = F.linear(x,kw,kb).reshape(len(x),len(seq),h,c).transpose(1,2)
    return ((q @ k.transpose(2,3))*(c**-.5)).softmax(-1)[:,:,0,1:]


def responses(layer, cls, patches, early):
    d,n,w = patches.shape
    a = layer.attn
    h = a.num_heads
    c = w//h
    qw,kw,vw = a.in_proj_weight.chunk(3)
    qb,kb,_ = a.in_proj_bias.chunk(3)
    z = layer.ln_1(cls)
    x = layer.ln_1(patches).transpose(0,1)
    q = F.linear(z,qw,qb).reshape(2,n,h,c)
    # Hold every key at the observed state, including the CLS key.
    self_key = F.linear(z[0],kw,kb).reshape(n,h,c)
    own = (q*self_key).sum(-1,keepdim=True)*(c**-.5)
    k = F.linear(x,kw,kb).reshape(n,d,h,c).transpose(1,2)
    val = F.linear(x,vw).reshape(n,d,h,c).transpose(1,2)
    dot = (q.unsqueeze(-2) @ k.transpose(2,3)).squeeze(-2)*(c**-.5)
    p,mass,scale,unit,e = factor(dot,own)
    report,err = diagnostic(dot,mass,scale,unit,early)
    raw = (p.unsqueeze(-2) @ val).squeeze(-2).flatten(2)
    return F.linear(raw,a.out_proj.weight),report,torch.stack([e,err])


def forward(reader, pixels):
    visual = reader.visual
    x = visual.conv1(pixels).flatten(2).transpose(1,2)
    x = torch.cat((visual.class_embedding.expand(len(x),1,-1),x),1)
    seq = visual.ln_pre(x+visual.positional_embedding).transpose(0,1)
    for layer in reader.blocks[:-2]:
        seq = layer(seq)
    first,last = reader.blocks[-2:]
    early = weights(first,seq)
    actual = first(seq)
    cls = finish(first,messages(first,seq[0],seq[1:])[[2,0]])
    z,r,e = responses(last,cls,actual[1:],early)
    y = ((z-z.mean(-1,keepdim=True))*visual.ln_post.weight) @ visual.proj
    return F.normalize(y,dim=2),r,e
