"""Second angular moment in each photo's three spatial coordinates."""

import torch


ARMS = ("native", "locked")
VARIANTS = ("own", "axis", "axis_reversed", "along", "isotropic", "shuffled",
            "marginal", "energy", "ring")
KEYS = tuple(a+"_"+k for a in ARMS for k in VARIANTS)


def angular(detail, basis, profile):
    """A zero word direction is uninformative. Return gallery x query x word."""
    coords = detail@basis
    energy = coords.square().sum(2, keepdim=True)
    power = (coords@profile).square()
    along = torch.where(profile.square().sum(1,keepdim=True)>1e-10, power, energy/3)
    return (3*along-energy)/2, energy[:,:,0]


def scores(p, y, geom, moment, energy, wrong, expected):
    weight = y[:,None]*p[None]
    w = p@y.T
    specific = (weight*moment).sum(2).T
    scrambled = (weight*moment[:,:,wrong]).sum(2).T
    avg = (y[:,None]*moment).sum(2).T
    iso = energy.T/3
    return dict(own=w*geom, axis=(w+specific)*geom, axis_reversed=(w-specific)*geom,
                along=(w*(1+iso)+(2/3)*specific)*geom, isotropic=w*(1+iso)*geom,
                shuffled=(w+scrambled)*geom, marginal=w*(1+avg)*geom,
                energy=w*(1+energy.T)*geom, ring=w*(1+energy.T-expected)*geom)
