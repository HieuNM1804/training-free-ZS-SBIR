"""Separate self-value removal from expansion of the patch message, holding attention ratios fixed."""

from itertools import product

import torch
from torch.nn import functional as F

from tf_sbir.successive_patch_writes import finish


AXES = ("initial_query","remove_self","expand_patches","bypass_mlp")
KEYS = tuple("path_"+"".join(map(str,x)) for x in product((0,1),repeat=4))
STATS = ("self_mass","self_norm","patch_norm","added_patch_norm","cos_removed_added",
         "clsnorm","norm_change","angle_pre_post","cos_added_self","cos_added_patch")


def decompose(reader,seq):
    last,vis = reader.blocks[-1],reader.visual
    att = last.attn
    d,n,w = seq.shape
    h,c = att.num_heads,w//att.num_heads
    wq,wk,wv = att.in_proj_weight.chunk(3)
    bq,bk,bv = att.in_proj_bias.chunk(3)
    z = last.ln_1(seq).transpose(0,1)
    init = vis.ln_pre(vis.class_embedding+vis.positional_embedding[0])
    q = torch.stack((z[:,0],last.ln_1(init).expand(n,-1)))
    q = F.linear(q,wq,bq).reshape(2,n,h,1,c)
    k = F.linear(z,wk,bk).reshape(n,d,h,c).transpose(1,2)
    v = F.linear(z,wv).reshape(n,d,h,c).transpose(1,2)
    logits = (q @ k.transpose(-2,-1))*(c**-.5)
    a = logits.softmax(-1)
    def linear(y):
        return F.linear(y.squeeze(-2).flatten(-2),att.out_proj.weight)
    own = linear(a[...,:1] @ v[:,:,:1])
    patch = linear(a[...,1:] @ v[:,:,1:])
    boosted = linear(logits[...,1:].softmax(-1) @ v[:,:,1:])
    extra = boosted-patch
    base = seq[0]+att.out_proj(bv)
    before = base+own+patch
    after = base+boosted
    norm = lambda x:x.norm(dim=-1)
    cosine = lambda x,y:F.cosine_similarity(x,y,dim=-1)
    stats = torch.stack((a[...,0,0].mean(-1),norm(own),norm(patch),norm(extra),cosine(-own,extra),
                         norm(before),norm(after-before),cosine(before,after),cosine(after-before,-own),
                         cosine(after-before,extra)),-1)
    hidden = torch.stack((before,base+own+boosted,base+patch,after),1)
    with_mlp = finish(last,hidden)
    y = torch.stack((with_mlp,hidden),2).reshape(-1,n,w)
    out = F.normalize(vis.ln_post(y) @ vis.proj,dim=-1)
    return out,stats.transpose(0,1)
