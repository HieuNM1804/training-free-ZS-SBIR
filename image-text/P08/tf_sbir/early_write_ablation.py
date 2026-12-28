"""Which part of a late patch read changes when an earlier message is withheld?"""

import torch
from torch.nn import functional as F

from tf_sbir.successive_patch_writes import messages, finish


KEYS = ("original","observed","withheld","mass","positions","key","query")


def components(layer, cls, patches):
    # cls[0] withheld the preceding patch transmission. cls[1] received it.
    d, n, width = patches.shape
    attn = layer.attn
    h = attn.num_heads
    c = width//h
    wq,wk,wv = attn.in_proj_weight.chunk(3)
    bq,bk,_ = attn.in_proj_bias.chunk(3)
    x = layer.ln_1(cls)
    p = layer.ln_1(patches).transpose(0,1)
    q = F.linear(x,wq,bq).reshape(2,n,h,c)
    self_key = F.linear(x,wk,bk).reshape(2,n,h,c)
    k = F.linear(p,wk,bk).reshape(n,d,h,c).transpose(1,2)
    v = F.linear(p,wv).reshape(n,d,h,c).transpose(1,2)
    scores = (q.unsqueeze(-2) @ k.transpose(2,3)).squeeze(-2)
    # Patch keys and values never change. Only the CLS token was updated.
    def weight(i,j):
        own = (q[i]*self_key[j]).sum(-1,keepdim=True)
        return (torch.cat((own,scores[i]),-1)*(c**-.5)).softmax(-1)[...,1:]
    on, off = weight(1,1), weight(0,0)
    mass0 = off.sum(-1,keepdim=True)
    mass1 = on.sum(-1,keepdim=True)
    loc0 = (scores[0]*(c**-.5)).softmax(-1)
    loc1 = (scores[1]*(c**-.5)).softmax(-1)
    maps = torch.stack((on,off,mass0*loc1,mass1*loc0,weight(1,0),weight(0,1)))
    z = (maps.unsqueeze(-2) @ v).squeeze(-2).flatten(2)
    errors = torch.stack(((mass0*loc0-off).abs().max(),(mass1*loc1-on).abs().max()))
    return F.linear(z,attn.out_proj.weight), errors


def forward(reader, pixels):
    visual = reader.visual
    x = visual.conv1(pixels).flatten(2).transpose(1,2)
    x = torch.cat((visual.class_embedding.expand(len(x),1,-1),x),1)
    seq = visual.ln_pre(x+visual.positional_embedding).transpose(0,1)
    for layer in reader.blocks[:-2]:
        seq = layer(seq)
    first,last = reader.blocks[-2:]
    after = first(seq)
    cls = finish(first,messages(first,seq[0],seq[1:])[[0,2]])
    z, error = components(last,cls,after[1:])
    directions = ((z-z.mean(-1,keepdim=True))*visual.ln_post.weight) @ visual.proj
    raw = z[0] @ visual.proj
    out = F.normalize(torch.cat((raw[None],directions)),dim=2)
    return dict(zip(KEYS,out.unbind(0),strict=True)), error.max()
