"""Per-image invariants for patch layout changes at a fixed displacement profile."""

import torch
from torch.nn import functional as F


def descriptor(unit, basis):
    """A unit representative of the orbit under orthogonal changes in the complement.

    The last coordinate is the invariant radius. Neither a second image nor
    gallery statistics enter this representation.
    """
    x = unit.to(dtype=basis.dtype)
    projected = x @ basis
    radius = (x - projected @ basis.T).norm(dim=1, keepdim=True)
    return torch.cat([projected, radius], 1).to(unit.dtype)


def controls(site, basis):
    result = descriptor(site, basis)
    profile = result[:, :-1]
    # The direction alone discards the amount of spatially repeated structure.
    return result, F.normalize(profile), profile.norm(dim=1)
