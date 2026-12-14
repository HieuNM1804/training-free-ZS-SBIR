"""Cross final CLS attention redistribution with a constant query and two output paths."""

import torch
from torch.nn import functional as F

from tf_sbir.successive_patch_writes import finish

CONDITIONS = ("original","redistributed","initial","static")
KEYS = tuple(f"{part}_{condition}" for part in ("cls","patch") for condition in CONDITIONS)


def outputs(reader,seq):
    layer = reader.blocks[-1]
    visual = reader.visual
    attn = layer.attn
    d,n,w = seq.shape
    h,c = attn.num_heads,w//attn.num_heads
    wq,wk,wv = attn.in_proj_weight.chunk(3)
    bq,bk,bv = attn.in_proj_bias.chunk(3)
    z = layer.ln_1(seq).transpose(0,1)
    initial = visual.ln_pre(visual.class_embedding+visual.positional_embedding[0])
    inp = torch.stack((z[:,0],layer.ln_1(initial).expand(n,-1)))
    q = F.linear(inp,wq,bq).view(2,n,h,1,c)
    k = F.linear(z,wk,bk).view(n,d,h,c).transpose(1,2)
    v = F.linear(z,wv).view(n,d,h,c).transpose(1,2)
    logits = (q @ k.transpose(-1,-2))*(c**-.5)
    a = logits.softmax(-1)
    patches = a[...,1:]
    total = patches.sum(-1,keepdim=True)
    # Is CLIP Cross-Eyed? section 5.2, redistribution applied to the final CLS row per head.
    if total.min()<=0:
        raise ValueError("No patch mass available for redistribution")
    conditional = patches/total
    ar = torch.cat((torch.zeros_like(a[...,:1]),conditional),-1)
    weights = torch.stack((a[0],ar[0],a[1],ar[1]))
    all_values = (weights @ v).squeeze(-2).flatten(-2)
    state = seq[0]+attn.out_proj(all_values+bv)
    cls = F.normalize(visual.ln_post(finish(layer,state)) @ visual.proj,dim=-1)
    patch_values = (weights[...,1:] @ v[:,:,1:]).squeeze(-2).flatten(-2)
    msg = F.linear(patch_values,attn.out_proj.weight)
    patch = F.normalize(((msg-msg.mean(-1,keepdim=True))*visual.ln_post.weight) @ visual.proj,dim=-1)
    error = (conditional-logits[...,1:].softmax(-1)).abs().max()
    return torch.cat((cls,patch)),error
