"""Endpoint-stable integration for a covariance ray under a uniform prior."""

import torch

from tf_sbir.directional_sketch_law import quadrature


def integral(squares,delta,nodes):
    # t=1-v^4 clusters nodes near the positive-definite boundary.
    # Write 1+t*d as v^4+(1-v^4)*(1+d), avoiding cancellation at d=-1.
    v,w=quadrature(nodes,delta.dtype,delta.device)
    gap=v.pow(4)[None,:,None]
    shape=gap+(1-gap)*(1+delta[:,None,:]).clamp_min(0)
    prior=(4*v.pow(3)*w).log()
    cost=squares@shape.reciprocal().transpose(1,2)
    base=prior-.5*shape.log().sum(2)
    density=base[:,None,:]-.5*delta.shape[1]*cost.clamp_min(torch.finfo(cost.dtype).tiny).log()
    return torch.logsumexp(density,dim=2).T


def refined(u,delta,vec,counts):
    sq=(u@vec).square()
    sq=sq/sq.sum(2,keepdim=True).clamp_min(torch.finfo(sq.dtype).tiny)
    empty=u.norm(dim=1)<1e-8
    return [integral(sq,delta,n).masked_fill(empty[:,None],0) for n in counts]
