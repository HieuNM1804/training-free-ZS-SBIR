"""Compare a field-conditioned response to the average seen-photo response without a test estimate."""

import torch
from torch.nn import functional as F


def moment(z):
    a=z.double()
    return (a.T@a/len(a)).float()


def offset(target,operator,block=256):
    return torch.cat([((z@operator)*z).sum((1,2)) for z in target.split(block)])


def templates(ref):
    x=ref["contrast"]
    # The isotropic reference is the mean response after an independent
    # uniform rotation of the contrast direction on the centered subspace.
    o=torch.eye(x.size(1),device=x.device)
    p=(o-1./x.size(1))/(x.size(1)-1)
    return {"seen":moment(x),"isotropic":p,"wrong_axis":moment(x.roll(137,1)),
            "misregistered":moment(ref["misregistered"]),"pc1":moment(ref["pc1"]),
            "even":moment(x[::2]),"odd":moment(x[1::2])}


def normalized_center(x,mean):
    return F.normalize(x-mean,dim=1)
