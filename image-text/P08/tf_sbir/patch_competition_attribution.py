"""An exact spatial factorization of a word's Hellinger affinity at fixed CLIP logits."""

import torch
from torch.nn import functional as F


def log_affinity(log_mass, field):
    """Log BC(a_i, a_i exp(field_i)/E_a exp(field)); sums over position."""
    return torch.logsumexp(log_mass + .5 * field, 1) - .5 * torch.logsumexp(log_mass + field, 1)


def factors(mass, logits):
    # Subtract the per-position mean over words, which removes the arbitrary
    # common shift of all local logits, before isolating the denominator.
    centered = logits - logits.mean(-1, keepdim=True)
    negative_partition = -torch.logsumexp(centered, dim=2, keepdim=True)
    lw = mass.log().unsqueeze(-1)
    intrinsic = log_affinity(lw, centered)
    common = log_affinity(lw, negative_partition)
    observed = log_affinity(lw, centered + negative_partition)
    interaction = observed - intrinsic - common
    return observed, intrinsic, common, interaction


def explicit(mass, logits):
    """Materialize the product measure on two independently sampled positions."""
    y = logits - logits.mean(-1, keepdim=True)
    z = -torch.logsumexp(y, 2, keepdim=True)
    independent = y[:, :, None, :] + z[:, None, :, :]
    coupling = mass[:, :, None] * mass[:, None, :]
    return log_affinity(coupling.flatten(1).log().unsqueeze(-1), independent.flatten(1, 2))


def compute(u, delta, raw, words):
    weights = delta.norm(dim=2)
    amount = weights.sum(dim=1, keepdim=True).clamp_min(1e-20)
    mass = weights / amount
    direction = F.normalize(raw, dim=2)
    centered = direction - (mass.unsqueeze(-1) * direction).sum(1, keepdim=True)
    logits = 100 * ((u[:, None] + amount.unsqueeze(-1) * centered) @ words.T)
    observed, intrinsic, global_factor, dependence = factors(mass, logits)
    mean = (mass[:, :, None] * logits.softmax(2)).sum(1)
    direct = (mass[:, :, None] * logits.softmax(2).sqrt()).sum(1) / mean.clamp_min(1e-35).sqrt()
    error = (direct - observed.exp()).abs().max()
    return dict(observed=observed, intrinsic=intrinsic, global_factor=global_factor,
                dependence=dependence), error, mass, logits
