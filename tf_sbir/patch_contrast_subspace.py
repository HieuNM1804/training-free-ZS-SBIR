"""An image-specific CLIP direction queried against spatial variation in an independent photo."""

import torch
from torch.nn import functional as F


def center(z):
    return z-z.mean(-1,keepdim=True)


def residual(z):
    x=center(z)
    return x-x.mean(1,keepdim=True)


def directions(h,field,order):
    """Return unit directions from the true field, a reassignment, the patch mean and PC1."""
    x=residual(h)
    s=field.double()-field.double().mean(1,keepdim=True)
    z=x.double()
    gram=z @ z.transpose(1,2)
    _,v=torch.linalg.eigh(gram.cpu())
    pc=v[:,:,-1].to(h.device)
    def project(t):
        return F.normalize((t[:,None,:]@z).squeeze(1),dim=1).float()
    return {"contrast":project(s),"misregistered":project(s[:,order]),
            "mean":F.normalize(center(h.mean(1)),dim=1),"pc1":project(pc)}


def photo_factor(h):
    """Factor of the unit Frobenius covariance, computed without materializing a 768-square matrix."""
    x=residual(h)
    gram=x@x.transpose(1,2)
    divisor=gram.flatten(1).norm(dim=1).clamp_min(1e-20).sqrt()
    return x/divisor[:,None,None]


def energy(directions,factor):
    proj=directions@factor.flatten(0,1).T
    return proj.view(len(directions),len(factor),factor.shape[1]).square().sum(2)


def extract(reader,pixels,order):
    v=reader.visual
    x=v.conv1(pixels).flatten(2).transpose(1,2)
    t=x+v.positional_embedding[1:]
    field=(center(t.double()).square().mean(2)+v.ln_pre.eps).rsqrt()
    initial=v.ln_pre(torch.cat([v.class_embedding.expand(len(x),1,-1),x],1)+v.positional_embedding)
    seq=initial.transpose(0,1)
    for block in reader.blocks[:8]:
        seq=block(seq)
    h=seq[1:].transpose(0,1)
    a=directions(h,field,order)
    a["wrong_feature"]=a["contrast"].roll(137,1)
    a["initial"]=F.normalize((center(field).float()[:,None,:]@residual(initial[:,1:])).squeeze(1))
    a["covariance"]=photo_factor(h)
    return a
