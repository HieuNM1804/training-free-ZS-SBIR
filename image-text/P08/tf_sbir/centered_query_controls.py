"""Decompose changes in CLS query around the original and intervened fixed reference means."""

import torch
from torch.nn import functional as F


KEYS = ("original","center","radius","direction","center_radius","center_direction",
        "radius_direction","query","fixed_ratio","permuted","opposite")
COLUMNS = ("norm_before","norm_after","cosine","opposite_error","permutation_error","no_direction")


def route(states,mean,ratio):
    x,y = states[0]-mean[0], states[1]-mean[1]
    a,b = mean
    old = x.norm(dim=1,keepdim=True)
    new = y.norm(dim=1,keepdim=True)
    u = F.normalize(x,dim=1)
    v = F.normalize(y,dim=1)
    invalid = (old<=1e-10)|(new<=1e-10)
    v = torch.where(new<=1e-10,u,v)
    u = torch.where(old<=1e-10,v,u)
    c = (u*v).sum(1,keepdim=True).clamp(-1,1)
    direction = v-c*u
    # Match the angle from x and the final radius. The target image is not accessed.
    rev = c*u-direction
    tmp = direction.roll(137,dims=1)
    tmp = tmp - (tmp*u).sum(1,keepdim=True)*u
    axis = F.normalize(direction,dim=1)
    tmp = tmp - (tmp*axis).sum(1,keepdim=True)*axis
    shuffled = c*u + direction.norm(dim=1,keepdim=True)*F.normalize(tmp,dim=1)
    def error(z):
        return torch.maximum((z.norm(dim=1,keepdim=True)-1).abs(), ((z*u).sum(1,keepdim=True)-c).abs())
    choices = (states[0],b+x,a+new*u,a+old*v,b+new*u,b+old*v,a+y,states[1],b+ratio*x,
               b+new*shuffled,b+new*rev)
    stats = torch.cat((old,new,c,error(rev),error(shuffled),invalid.float()),dim=1)
    return torch.stack(choices),stats
