"""Compare normalized measures of CLIP's 49 original visual patch messages."""

import torch
from torch.nn import functional as F


def prepare(vectors, mass):
    z = F.normalize(vectors.float(), dim=-1).half()
    w = F.normalize(mass.float(), p=1, dim=-1)
    gram = (z @ z.transpose(-2,-1)).float().clamp(-1,1)
    weights = w[:,:,None]*w[:,None,:]
    quad = (gram.square()*weights).sum((1,2)).clamp_min(1e-15).sqrt()
    rbf = ((30*(gram-1)).exp()*weights).sum((1,2)).clamp_min(1e-15).sqrt()
    return z, w, quad, rbf


def pair(query, gallery):
    q, wq, q_quad, q_rbf = query
    g, wg, g_quad, g_rbf = gallery
    nq, ng = len(q), len(g)
    dots = (q.flatten(0,1) @ g.flatten(0,1).T).view(nq,49,ng,49).transpose(1,2)
    def kernel_average(k):
        return ((k*wg[None,:,None,:]).sum(3)*wq[:,None,:]).sum(2)
    raw = dots.float().clamp_(-1,1)
    quad = kernel_average(raw.square()) / (q_quad[:,None]*g_quad)
    rbf = kernel_average((30*(raw-1)).exp()) / (q_rbf[:,None]*g_rbf)
    # Directional maximum is a diagnostic as it lacks an independent-image cosine map.
    forward = (dots.amax(3).float()*wq[:,None,:]).sum(2)
    backward = (dots.amax(2).float()*wg[None,:,:]).sum(2)
    return {"quadratic":quad,"gaussian":rbf,"nearest":(forward+backward)/2}
