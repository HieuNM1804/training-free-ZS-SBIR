"""Separate radial composition from correspondence in off-diagonal patch similarity."""

import torch
from torch.nn import functional as F


def rings(grid,side=7,control=False):
    k=torch.arange(side*side,device=grid.left.device)
    n=(side-1)/2
    radius=(k//side-n).square()+(k%side-n).square()
    _,ids=torch.unique(radius,return_inverse=True)
    if control:
        ids=ids[grid.order]
    return ids


def basis(grid,side=7,control=False):
    idx=rings(grid,side,control)
    pairs=torch.sort(torch.stack([idx[grid.left],idx[grid.right]],1),1).values
    _,which=torch.unique(pairs,dim=0,return_inverse=True)
    return F.normalize(F.one_hot(which).double(),dim=0)


def split(x,axes):
    # Conditional expectation over the assignment of coordinates to sites
    # within each radius, computed analytically on the fixed edge vector.
    mean=x.double()@axes
    rest=x.double()-mean@axes.T
    return mean.float(),rest.float()
