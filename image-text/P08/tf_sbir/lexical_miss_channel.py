"""Retain the probability of failing to nominate a shared public noun."""

import torch
from torch.nn import functional as F


def evidence(mass, patches, prior):
    # Taking a proposal from (prior + patch)/2 and retaining 2 sqrt(pq)/(p+q)
    # has accepted mass sqrt(pq). The lost probability is squared Hellinger
    # distance. A missing nomination supplies no word-specific likelihood.
    p = prior[:, None, :]
    accept = (p * patches).sqrt()
    residual = .5 * (p.sqrt() - patches.sqrt()).square()
    weighted = mass.unsqueeze(2)
    agreed = (weighted * accept).sum(1)
    refused = (weighted * residual).sum(1)
    location = (weighted * patches).sum(1)
    global_support = (prior * location).sqrt().sum(1, keepdim=True)
    support = agreed.sum(1, keepdim=True)
    missing = refused.sum(1, keepdim=True)
    error = torch.stack([(support + missing - 1).abs().max(), (support - global_support).max(),
                         (agreed + refused - .5 * (prior + location)).abs().max()]).max()
    return dict(accepted=F.normalize(agreed, p=1), retained=agreed + missing / agreed.shape[1],
                arithmetic=agreed + refused, support=support, global_support=global_support,
                mean_patch=location), error


def read(x, u, delta, raw, words, prior):
    length = delta.norm(dim=2)
    radius = length.sum(1, keepdim=True).clamp_min(1e-20)
    mass = length / radius
    direction = F.normalize(raw, dim=2)
    center = (mass[:, :, None] * direction).sum(1, keepdim=True)
    logits = 100 * ((u[:, None] + radius[:, :, None] * (direction - center)) @ words.T)
    patch = logits.softmax(2)
    # Write the fixed global logit displacement as a change of prior.
    shift = 100 * ((x - u) @ words.T)
    updated = (prior.clamp_min(1e-35).log() + shift).softmax(1)
    return evidence(mass, patch, updated)
