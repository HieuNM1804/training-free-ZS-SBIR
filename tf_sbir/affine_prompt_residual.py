"""What survives a shared domain translation before the final text normalization?"""

import torch
from torch.nn import functional as F


TERMS = ("shared","specific","ln_scale","l2_scale")
SCORES = ("forward","reverse","shared","shared_reverse","specific","specific_reverse",
          "shuffled","shuffled_reverse","scales","scales_reverse","content","content_reverse",
          "common_only","common_reverse")


def mean2(z):
    return z.mean(0)


def diff(z):
    return z[1]-z[0]


def centered(z,axis=0):
    return z-z.mean(axis,keepdim=True)


def paired(z,delta):
    return torch.stack([mean2(z)-delta*.5,mean2(z)+delta*.5])


def translate(z,delta):
    return paired(z,mean2(delta).expand_as(delta))


def lift(x,gain,bias,proj,eps=1e-5):
    h = centered(x,-1)
    s = (h.square().mean(-1,keepdim=True)+eps).rsqrt()
    v = (h*gain)@proj
    c = bias@proj
    q = s*v+c
    t = q.norm(dim=-1,keepdim=True).reciprocal()
    return t*q,v,s,q,t


def decomposition(x,gain,bias,proj):
    y,v,s,q,t = lift(x,gain,bias,proj)
    # Each product uses the symmetric two-point identity for a finite difference.
    amount = mean2(t)*mean2(s)
    shift = mean2(diff(v))
    terms = torch.stack([amount*shift,amount*(diff(v)-shift),
                         mean2(t)*mean2(v)*diff(s),mean2(q)*diff(t)])
    torch.testing.assert_close(terms.sum(0),diff(y),atol=1e-9,rtol=1e-9)
    return y,terms


def by_length(lengths,seed=42):
    generator = torch.Generator().manual_seed(seed)
    result = torch.arange(len(lengths))
    for n in lengths.unique():
        ids = torch.where(lengths.cpu()==n.cpu())[0]
        ids = ids[torch.randperm(len(ids),generator=generator)]
        result[ids] = ids.roll(1)
    return result.to(lengths.device)


def banks(x,gain,bias,proj,lengths):
    y,terms = decomposition(x,gain,bias,proj)
    delta = diff(x)
    shared = translate(x,delta)
    specific = paired(x,centered(delta))
    perm = by_length(lengths)
    shuffled = paired(x,delta[perm])
    outputs = [lift(z,gain,bias,proj)[0] for z in (shared,specific,shuffled)]
    norms = terms[2:].sum(0)
    content = terms[:2].sum(0)
    # Keep the exact midpoint and vary only the signed evidence in the last three controls.
    # These are logit interventions. Do not normalize the partial logit contributions again.
    constant = mean2(diff(y)).expand_as(diff(y))
    tables = torch.stack([y,*outputs,paired(y,norms),paired(y,content),paired(y,constant)])
    return tables,terms,perm


def attribution(x,terms):
    # Rows are examples, columns are the 601 words. Softmax ignores a constant per example.
    d = centered((x@terms.transpose(1,2)),-1)
    net = d.sum(0,keepdim=True)
    total = torch.cat([net,d],0)
    return torch.stack([(total*net).mean(2),total.square().mean(2)],-1).transpose(0,1)


def explained(x,tables):
    raw = x@(tables[:,1]-tables[:,0]).transpose(1,2)
    d = centered(raw,-1)
    net = d[:1]
    return torch.stack([(d*net).mean(2),d.square().mean(2),(d-net).square().mean(2)],-1).transpose(0,1)
