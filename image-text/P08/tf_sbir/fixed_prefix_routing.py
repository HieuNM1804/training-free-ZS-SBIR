"""Factor the causal prefix's outgoing attention edges, with no added prompts."""

from itertools import product
import math

import torch
from torch.nn import functional as F


FACTORS = ("mass","allocation","value")
CORNERS = tuple(product((0,1),repeat=3))


def paired_read(q,k,v,ka,kb,va,vb,corner):
    """Suffix queries read a prefix plus their causal suffix. B,H,L,C throughout."""
    m,r,c = corner
    scale = math.sqrt(q.shape[-1])
    suffix = (q@k.transpose(-2,-1))/scale
    n = q.shape[-2]
    future = torch.ones(n,n,device=q.device,dtype=torch.bool).triu(1)
    suffix = suffix.masked_fill(future,-torch.inf)
    pre = [(q@x.transpose(-2,-1))/scale for x in (ka,kb)]
    # The suffix logits compete against ONE log-partition for the whole prefix.
    vpre = pre[r].softmax(-1)@(va,vb)[c]
    prefix = pre[m].logsumexp(-1,keepdim=True)
    weights = torch.cat((prefix,suffix),-1).softmax(-1)
    mass = weights[...,:1]
    y = mass*vpre+weights[...,1:]@v
    return y,mass


def linear(x,s,name):
    return F.linear(x,s[name+".weight"],s[name+".bias"])


def norm(x,s,name):
    return F.layer_norm(x,(x.shape[-1],),s[name+".weight"],s[name+".bias"],1e-5)


def project(x,s,name,heads):
    n,l,d = x.shape
    u = norm(x,s,name+".ln_1")
    z = F.linear(u,s[name+".attn.in_proj_weight"],s[name+".attn.in_proj_bias"])
    return z.view(n,l,3,heads,d//heads).permute(2,0,3,1,4).unbind(0)


def update(x,s,name,y):
    x = x+linear(y.transpose(1,2).reshape_as(x),s,name+".attn.out_proj")
    u = linear(norm(x,s,name+".ln_2"),s,name+".mlp.c_fc")
    return x+linear(u*torch.sigmoid(1.702*u),s,name+".mlp.c_proj")


def raw(q,k,v):
    a = (q@k.transpose(-2,-1))/math.sqrt(q.shape[-1])
    n = q.shape[-2]
    future = torch.ones(n,n,device=q.device,dtype=torch.bool).triu(1)
    return a.masked_fill(future,-torch.inf).softmax(-1)@v


def output(x,s,idx):
    ht = x[torch.arange(len(x),device=x.device),idx]
    return F.normalize(norm(ht,s,"ln_final")@s["text_projection"],dim=-1)


def factor(s,ids,boundary=5,blocks=12,heads=8):
    """Compute eight endpoints. The two true text sequences supply the prefix KV tables."""
    assert torch.equal(ids[0,:,boundary:],ids[1,:,boundary:])
    assert torch.equal(ids[:,:,:boundary],ids[:,:1,:boundary].expand_as(ids[:,:,:boundary]))
    n,length = ids.shape[1:]
    end = ids[0].argmax(1)
    assert (end>=boundary).all()
    x = F.embedding(ids.flatten(0,1),s["token_embedding.weight"])+s["positional_embedding"][:length]
    suffix = [x[:n,boundary:]]*len(CORNERS)
    history,errors,parts = [],[],[]
    for i in range(blocks):
        name = f"transformer.resblocks.{i}"
        q,k,v = project(x,s,name,heads)
        ka,kb = k[:1,:,:boundary],k[n:n+1,:,:boundary]
        va,vb = v[:1,:,:boundary],v[n:n+1,:,:boundary]
        x = update(x,s,name,raw(q,k,v))
        q2,k2,v2 = project(torch.cat(suffix),s,name,heads)
        mixed,masses = [],[]
        args = zip(q2.chunk(8),k2.chunk(8),v2.chunk(8),CORNERS,strict=True)
        for qs,ks,vs,corner in args:
            y,mass = paired_read(qs,ks,vs,ka,kb,va,vb,corner)
            mixed.append(y)
            masses.append(mass[torch.arange(n,device=x.device),:,end-boundary,0].mean(1))
        suffix = update(torch.cat(suffix),s,name,torch.cat(mixed)).chunk(8)
        exact = torch.cat((suffix[0],suffix[-1]))-x[:,boundary:]
        errors.append(exact.abs().max())
        history.append(torch.stack(masses))
        # The same lens at each depth, never used to select a layer.
        parts.append(output(torch.cat(suffix),s,(end-boundary).repeat(8)).view(8,n,-1))
    direct = output(x,s,end.repeat(2)).view(2,n,-1)
    return torch.stack(parts),direct,torch.stack(history),torch.stack(errors)


def shapley(t):
    """The first axis indexes all binary combinations in CORNERS order."""
    assert t.shape[0]==8
    out = []
    for bit in (4,2,1):
        out.append(sum((t[x|bit]-t[x])/(6 if x.bit_count()==1 else 3)
                       for x in range(8) if not (x&bit)))
    return torch.stack(out)


def decompose(t):
    """t has shape 8 x vocabulary x embedding. Separate a constant and noun-dependent part."""
    t = t.double()
    changes = shapley(t)
    net = t[7]-t[0]
    torch.testing.assert_close(changes.sum(0),net,atol=1e-10,rtol=0)
    components = torch.cat((net[None],changes))
    center = components.mean(1,keepdim=True).expand_as(components)
    rows = []
    for u in (components,center,components-center):
        power = u.square().sum(-1)
        shared = (u*u[:1]).sum(-1)
        rows.append(torch.stack((power,shared),-1))
    return torch.stack(rows)
