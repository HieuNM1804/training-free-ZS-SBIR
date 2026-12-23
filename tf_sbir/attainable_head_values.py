"""Directions that attention can and cannot change when its 49 patch values are fixed."""

import torch
from torch.nn import functional as F


def affine_frame(value):
    shape=value.shape
    diff=(value[:,:,:-1].double()-value[:,:,-1:].double()).flatten(0,1).cpu()
    q,r=torch.linalg.qr(diff.transpose(1,2),mode="reduced")
    diag=r.diagonal(dim1=1,dim2=2).abs()
    # If values are repeated, keep only the numerically identified rows of the span.
    deficient=diag.min(1).values <= diag.max(1).values * (64*torch.finfo(torch.float32).eps)
    rank=torch.full((len(q),),shape[2]-1,dtype=torch.long)
    if deficient.any():
        _,s,vh=torch.linalg.svd(diff[deficient],full_matrices=False)
        valid=s>s[:,:1]*(64*torch.finfo(torch.float32).eps)
        q[deficient]=(vh*valid[:,:,None]).transpose(1,2)
        rank[deficient]=valid.sum(1)
    return q.reshape(shape[0],shape[1],shape[3],shape[2]-1).to(value),rank.reshape(shape[:2])


def inside(delta, frame):
    z=(delta.unsqueeze(2)@frame)@frame.transpose(2,3)
    return z.squeeze(2)


def bounded_operator(value, location):
    mean=(location.unsqueeze(2) @ value).squeeze(2)
    center=value-mean.unsqueeze(2)
    cov=center.transpose(2,3)@(location.unsqueeze(3)*center)
    scale=cov.diagonal(dim1=2,dim2=3).mean(2).clamp_min(1e-10)
    eye=torch.eye(value.shape[3],device=value.device)
    return torch.linalg.cholesky((cov/scale[:,:,None,None]+eye).double().cpu())


def revised(current, donor, frame, mode, factor=None):
    delta=donor-current
    attainable=inside(delta,frame)
    outside=delta-attainable
    if mode=="outside":d=outside
    elif mode=="inside":d=attainable
    elif mode=="whole":d=delta
    elif mode=="wrong":
        fake=delta-inside(delta,frame.roll(17,2))
        d=F.normalize(fake,dim=2)*outside.norm(dim=2,keepdim=True)
    elif mode=="bounded":
        d=torch.cholesky_solve(delta.double().cpu().unsqueeze(3),factor).squeeze(3).to(delta)
    else:raise ValueError(mode)
    return current+d


def limits(value, current, target, frame):
    delta=target-current
    par=inside(delta,frame)
    outside=delta-par
    error=outside.norm(dim=2)
    # A hyperplane normal to the attainable part gives a second certified lower bound
    # when coefficients must also be nonnegative. It is orthogonal to the affine error.
    direction=F.normalize(par,dim=2)
    support=(value@direction.unsqueeze(3)).squeeze(3).max(2).values
    extra=((target*direction).sum(2)-support).clamp_min(0)
    norm=delta.norm(dim=2)
    return error, (error.square()+extra.square()).sqrt(), norm
