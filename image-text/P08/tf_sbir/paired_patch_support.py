"""Spatial alignment diagnostics. These scalar maps never enter the locked retrieval model."""

import torch
from torch.nn import functional as F

from tf_sbir.static_patch_read import filters

MAPS = ("detail","multiplier","native","static","native_attention","static_attention","cls_offset")
PAIRS = (("detail","detail"),("multiplier","multiplier"),("native","native"),("static","static"),
         ("native","static"),("static","native"),("detail","native"),("detail","static"),
         ("detail","cls_offset"),("multiplier","native"),("multiplier","static"),
         ("detail","native_attention"),("detail","static_attention"),
         ("native_attention","native_attention"),("static_attention","static_attention"))


def unit(x):
    return F.normalize(x-x.mean(-1,keepdim=True),dim=-1)


def measure(reader,pixels,bank):
    visual = reader.visual
    v = visual.conv1(pixels)
    # Same original pixels for all arms. The detail probe uses the within-patch
    # variance of each channel and never produces input to CLIP.
    blocks = F.unfold(pixels,visual.conv1.kernel_size,stride=visual.conv1.stride)
    detail = blocks.reshape(len(v),3,-1,blocks.shape[-1]).var(2,correction=0).mean(1).sqrt()
    seq = torch.cat((visual.class_embedding.expand(len(v),1,-1),v.flatten(2).transpose(1,2)),1)
    x = seq+visual.positional_embedding
    multiplier = x[:,1:].var(-1,correction=0).add(visual.ln_pre.eps).rsqrt()
    seq = visual.ln_pre(x).transpose(0,1)
    for b in reader.blocks[:-1]:
        seq = b(seq)
    last = reader.blocks[-1]
    z = last.ln_1(seq).transpose(0,1)
    att = last.attn
    wq,wk,_ = att.in_proj_weight.chunk(3)
    bq,bk,_ = att.in_proj_bias.chunk(3)
    n,d,w = z.shape
    h,c = att.num_heads,w//att.num_heads
    q = F.linear(z[:,0],wq,bq).reshape(n,h,1,c)
    key = F.linear(z,wk,bk)
    k = key[:,1:].reshape(n,d-1,h,c).transpose(1,2)
    a = (q @ k.transpose(-2,-1)).squeeze(-2)*(c**-.5)
    t = F.linear(z[:,1:],bank).transpose(1,2)
    mu = key[:,1:].mean(1,keepdim=True)
    offset = ((key[:,1:]-mu)*(key[:,:1]-mu)).sum(-1)
    maps = torch.stack((detail,multiplier,a.mean(1),t.mean(1),a.softmax(-1).mean(1),
                        t.softmax(-1).mean(1),offset),dim=1)
    return unit(maps)
