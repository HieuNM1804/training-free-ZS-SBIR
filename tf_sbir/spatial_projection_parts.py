"""Split squared projection into its constant, one-site and interaction terms."""

import torch
from torch.nn import functional as F

KEYS = ("energy", "magnitude", "first_two", "rest", "second", "third",
        "reverse", "texture", "leverage", "interaction", "radial", "residual", "wrong")


def rings(device, side=7):
    xy = torch.arange(side,device=device)-(side-1)/2
    _, index = torch.unique((xy.square()[:,None]+xy.square()[None,:]).flatten(),return_inverse=True)
    return F.one_hot(index).double()


def parts(basis):
    """Uniform placement and then uniform placement within radius shells."""
    b = basis.double()
    m, n, _ = b.shape
    force = b@b.transpose(1,2)
    h = torch.eye(n,device=b.device,dtype=b.dtype)-1/n
    trace = force.diagonal(dim1=1,dim2=2).sum(1)
    mean = trace/(n-1)
    delta = force.diagonal(dim1=1,dim2=2)-trace[:,None]/n
    site = (n/(n-2))*(h*delta[:,None])@h
    hollow = force-mean[:,None,None]*h-site
    assert hollow.diagonal(dim1=1,dim2=2).abs().max()<1e-10
    assert hollow.sum(2).abs().max()<1e-5
    return mean, delta*(n/(n-2)), hollow


def radial(probe, shell):
    """Second moment of a uniform permutation restricted to each site's ring."""
    x = probe.double()
    total = x@shell
    square = x.square()@shell
    count = shell.sum(0)
    avg = total/count
    cov = avg[:,:,None]*avg[:,None]
    cov.diagonal(dim1=1,dim2=2).copy_((total.square()-square)/(count*(count-1)).clamp_min(1))
    moment = (shell@cov)@shell.T
    moment.diagonal(dim1=1,dim2=2).copy_((square/count)@shell.T)
    return moment


def encode(detail, basis):
    mean, delta, _ = parts(basis)
    mat = (basis.double()@basis.double().transpose(1,2)).flatten(1)
    return dict(basis=basis, mean=mean.float(), delta=delta.float(), matrix=mat.float(), detail=detail)


def scores(q, g, idx, shell):
    s = q["detail"]
    c = (s@g["basis"]).square().transpose(0,1)
    e = c.sum(-1)
    leverage = s.square()@g["delta"].T
    interaction = e-g["mean"][None]-leverage
    r = radial(s,shell).flatten(1).float()@g["matrix"].T
    reverse = (g["detail"]@q["basis"]).square().sum(-1)
    wrong = (s[:,idx]@g["basis"]).square().sum(-1).T
    return dict(energy=e, magnitude=c[:,:,0], first_two=c[:,:,:2].sum(-1),
                rest=c[:,:,1:].sum(-1), second=c[:,:,1], third=c[:,:,2],
                reverse=reverse, texture=s@g["detail"].T, leverage=leverage, interaction=interaction,
                radial=r, residual=e-r, wrong=wrong)
