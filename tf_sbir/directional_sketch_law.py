"""A directional likelihood of a sketch's normalization field, conditional on one photo."""

import math

import numpy as np
import torch
from torch.nn import functional as F


def helmert(n,device):
    j=torch.arange(1,n,dtype=torch.float64)
    k=torch.arange(n,dtype=torch.float64)[:,None]
    b=((k<j).double()-j*(k==j))/(j*(j+1)).sqrt()
    return b.to(device)


def contrast(field, basis):
    return F.normalize(field.double() @ basis,dim=1)


def scatter(features,grid,mode):
    n=int((1+math.sqrt(1+8*grid.left.numel()))/2)
    if mode=="residual":
        # Input is normalized squared distance modulo the two nuisance spaces.
        # Negate to recover the orientation of a similarity. Off-diagonal
        # row sums and the diagonal vanish for this residual.
        x=features.new_zeros(len(features),n,n,dtype=torch.double)
        x[:,grid.left,grid.right]=-features.double()
        return x+x.transpose(1,2)
    if mode=="gram":
        return features.double().view(-1,n,n)
    raise ValueError("Expected gram or residual")


def spectrum(features,grid,mode,basis):
    x=scatter(features,grid,mode)
    a=basis.T @ x @ basis
    n=a.size(1)
    identity=torch.eye(n,device=x.device,dtype=x.dtype)
    a=a-a.diagonal(dim1=1,dim2=2).mean(1)[:,None,None]*identity
    lam,vec=torch.linalg.eigh(a.cpu())
    lam,vec=lam.to(a.device),vec.to(a.device)
    # Set t=1 at the boundary of positive definiteness on this ray.
    # A zero ray yields the uniform law.
    scale=(-lam[:,:1]).clamp_min(1e-14)
    delta=lam/scale
    error=(a-(vec*lam[:,None,:]) @ vec.transpose(1,2)).abs().max()
    return delta, vec, error


def quadrature(count,dtype,device):
    x,w=np.polynomial.legendre.leggauss(count)
    return torch.tensor((x+1)/2,device=device,dtype=dtype),torch.tensor(w/2,device=device,dtype=dtype)


def prepare(delta,t):
    shape=1.+delta[:,None,:]*t[None,:,None]
    return shape.reciprocal(),-.5*shape.log().sum(2)


def conditional_scores(u,delta,vec,counts=(16,)):
    """Return the standardized score at zero and uniform-prior log Bayes factors.

    The sign of u is immaterial. Shapes are positive definite at every
    quadrature point. Evaluate in blocks so no pair statistics are required.
    """
    p=u.shape[1]
    sq=(u @ vec).square()
    sq=sq/sq.sum(2,keepdim=True).clamp_min(torch.finfo(sq.dtype).tiny)
    stat=(sq @ F.normalize(delta,dim=1)[:,:,None]).squeeze(2).T*math.sqrt(p*(p+2)/2)
    result=[stat]
    for m in counts:
        t,w=quadrature(m,delta.dtype,delta.device)
        prec,bias=prepare(delta,t)
        energy=sq @ prec.transpose(1,2)
        likelihood=bias[:,None,:]-(p/2)*energy.clamp_min(torch.finfo(energy.dtype).tiny).log()
        result.append(torch.logsumexp(likelihood+w.log(),dim=2).T)
    # A zero centered sketch carries no spatial evidence.
    empty=(u.norm(dim=1)<1e-8)[:,None]
    return [value.masked_fill(empty,0) for value in result]


def ray_score(field,photos,grid,mode,counts=(16,)):
    n=field.size(1)
    b=helmert(n,field.device)
    u=contrast(field,b)
    delta,vec,err=spectrum(photos,grid,mode,b)
    return conditional_scores(u,delta,vec,counts),err
