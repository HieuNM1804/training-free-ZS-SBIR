"""Spatial Hellinger agreement allowing nonnegative affine contrast dependence."""

import torch
from torch.nn import functional as F


def coordinate(mass, field):
    """Center and normalize in the probability measure over positions of one sketch."""
    mass = mass.double()
    mass = mass/mass.sum(-1, keepdim=True)
    u = field.double()
    u = u-(u*mass).sum(-1, keepdim=True)
    norm = (mass*u.square()).sum(-1, keepdim=True).sqrt()
    cutoff = torch.finfo(u.dtype).eps**.5*field.double().abs().amax(-1, keepdim=True)
    return torch.where(norm > cutoff, u/norm.clamp_min(1e-30), 0.)


def support(mass, patch, field):
    """Maximize <sqrt(p), (1+t*u)/sqrt(1+t^2)>_a over nonnegative affine profiles.

    The input patch probabilities are [batch, patch, word]. All reductions
    over positions use the same mass as the original local agreement.
    """
    mass = mass.double()
    mass = mass/mass.sum(-1, keepdim=True)
    u = coordinate(mass, field)
    root = patch.double().sqrt()
    base = (mass[:, :, None]*root).sum(1)
    slope = ((mass*u)[:, :, None]*root).sum(1)
    t = slope/base.clamp_min(1e-100)
    # The feasible interval enforces positivity only on the support of a.
    used = torch.where(mass > 0, u, 0.)
    upper = (-used.min(1, keepdim=True).values).clamp_min(1e-30).reciprocal()
    lower = -used.max(1, keepdim=True).values.clamp_min(1e-30).reciprocal()
    t = t.clamp(min=lower, max=upper)
    constrained = (base+t*slope)/torch.sqrt(1+t.square())
    unconstrained = torch.hypot(base, slope)
    bound = (mass[:, :, None]*patch.double()).sum(1).sqrt()
    return base, constrained, unconstrained, bound, t


def lexical(native, reflected, prior, mass, total, values, words, axis, pc):
    vectors = F.normalize(values, dim=2)
    avg = (mass[:, :, None]*vectors).sum(1, keepdim=True)
    local = native[:, None, :]+total[:, :, None]*(vectors-avg)
    patch = (100*(local @ words.T)).softmax(2)
    shift = 100*((reflected-native) @ words.T)
    factor = ((shift-shift.max(1, keepdim=True).values).exp()*prior).sqrt()
    base, primary, linear, bound, _ = support(mass, patch, axis)
    order = torch.randperm(mass.shape[1], generator=torch.Generator().manual_seed(42)).to(mass.device)
    perm = support(mass, patch, axis[:, order])[1]
    principal = support(mass, patch, pc)[1]
    vals = dict(original=base, contrast=primary, signed=linear, unrestricted=bound, permuted=perm, pc=principal)
    outputs = {k: F.normalize(v.float()*factor, dim=1, p=1) for k, v in vals.items()}
    energy = torch.stack([v.square().sum(1) for v in vals.values()], dim=1)
    violations = [(base-v).max() for v in vals.values()]+[(v-bound).max() for v in vals.values()]
    violations.append((primary-linear).max())
    return outputs, energy, torch.stack(violations).amax().clamp_min(0.)
