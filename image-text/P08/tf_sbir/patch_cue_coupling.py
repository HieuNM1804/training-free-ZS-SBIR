"""Couple word evidence and visual contributions while keeping both single-image marginals fixed."""

import torch
from torch.nn import functional as F


def overlap(mass, target_order, shift):
    """Joint law of two patch indices read at positions u and (u + shift) modulo one."""
    right = mass.cumsum(1)
    left = right - mass
    ordered = mass[:, target_order]
    end = ordered.cumsum(1)
    begin = end - ordered
    joint = torch.zeros_like(left[:, :, None] + begin[:, None, :])
    for period in (0., 1.):
        lo = torch.maximum(left[:, :, None], begin[:, None, :] - shift + period)
        hi = torch.minimum(right[:, :, None], end[:, None, :] - shift + period)
        joint += (hi - lo).clamp_min(0)
    joint = joint[:, :, target_order.argsort()]
    assert (joint.sum(1) - mass).abs().max() < 3e-6
    assert (joint.sum(2) - mass).abs().max() < 3e-6
    return joint


def components(u, patch, white, patch_parts, mass, variation, words, mu, transform):
    length = ((patch - mu) @ transform).norm(dim=1)
    centered = patch_parts - mass[:, :, None] * patch_parts.sum(1, keepdim=True)
    visual_parts = mass[:, :, None] * white[:, None, :] + (centered @ transform) / length[:, None, None]
    assert (visual_parts.sum(1) - white).abs().max() < 2e-6
    raw_direction = F.normalize(patch_parts, dim=2)
    raw_mean = (mass[:, :, None] * raw_direction).sum(1)
    loc = u[:, None, :] + variation[:, None, None] * (raw_direction - raw_mean[:, None, :])
    p = (100 * (loc @ words.T)).softmax(2)
    return p, visual_parts


def coupled_parts(b, mass):
    count = b.shape[1]
    device = b.device
    order = torch.arange(count, device=device)
    perm = torch.randperm(count, generator=torch.Generator().manual_seed(42)).to(device)
    different = overlap(mass, order, .5)
    shuffled = overlap(mass, perm, 0.)
    per_unit_mass = b / mass.clamp_min(1e-18)[:, :, None]
    whole = b.sum(1, keepdim=True)
    independent = mass[:, :, None] * whole
    squared = mass.square()
    # Move the self-comparisons to independent draws from their two diagonal marginals.
    reassigned = (independent - mass[:, :, None] * b
                  + (squared / squared.sum(1, keepdim=True))[:, :, None] * (mass[:, :, None] * b).sum(1, keepdim=True))
    result = {"independent": independent, "same": b, "opposite": different @ per_unit_mass,
              "shuffled": shuffled @ per_unit_mass, "replace_diagonal": reassigned}
    for comp in result.values():
        assert (comp.sum(1) - whole[:, 0]).abs().max() < 8e-5
    return result, different.diagonal(dim1=1, dim2=2).sum(1)


def geometry(patch_word_score, patch_visual, gallery_visual, word, *, cosine):
    dots = patch_visual @ gallery_visual.T
    numerator = (patch_word_score * dots).sum(1)
    if not cosine:
        return numerator
    gram = patch_visual @ patch_visual.transpose(1, 2)
    length = ((gram @ patch_word_score) * patch_word_score).sum(1).clamp_min(1e-28).sqrt()
    return word * (numerator / length).clamp(-1, 1)
