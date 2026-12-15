"""Select one of two independent photo words by a single spatial detection trial."""

import torch

from tf_sbir.conditional_spatial_axis import angular


ARMS = ("native", "locked")
VARIANTS = ("own", "axis", "vote", "reverse", "sketch", "shuffled", "uniform",
            "permutation_mean", "photo", "raw")
KEYS = tuple(a+"_"+k for a in ARMS for k in VARIANTS)


def select(law, power):
    return law*(1+power-(law*power).sum(-1,keepdim=True))


def scores(p, y, geom, moment, energy, wrong, expected=None):
    a, b = p[None], y[:,None]
    joint = a*b
    w = (p@y.T).T
    power = (2*moment+energy[:,:,None])/3
    mean = power.mean(2)
    z = (joint*power).sum(2)
    photo = (b*power).sum(2)
    sketch = (a*power).sum(2)
    delta = z-w*photo
    shuffled = power[:,:,wrong]
    values = dict(own=w, axis=w+1.5*z-.5*w*energy, vote=w+delta, reverse=w-delta,
                  sketch=w+z-w*sketch, shuffled=w+(joint*shuffled).sum(2)-w*(b*shuffled).sum(2),
                  uniform=w+z-w*mean, permutation_mean=w*(1+1.5*mean-.5*energy),
                  photo=w*(1+photo), raw=w+z)
    updated = select(b, power)
    err = torch.stack(((updated.sum(2)-1).abs().max(),(-updated).amax(),
                       ((a*updated).sum(2)-values["vote"]).abs().max(),
                       (values["vote"]-w-values["raw"]+values["photo"]).abs().max()))
    return {k:v.T*geom for k,v in values.items()}, err


def moments(q, y, power):
    """Permutation moments of per-pair agreement changes, without ranking or sampling."""
    q,y = [x.double()/x.double().sum(-1,keepdim=True) for x in (q,y)]
    power = power.double()
    w = (q*y).sum(1, keepdim=True)
    weight = y*(q-w)
    statistic = (weight*power).sum(1)
    squared = (power-power.mean(1,keepdim=True)).square().sum(1)
    var = weight.square().sum(1)*squared/(power.shape[1]-1)
    return torch.stack((statistic,var,w[:,0],(y*power).sum(1),power.mean(1),
                        .5*(y-select(y,power)).abs().sum(1)),1)
