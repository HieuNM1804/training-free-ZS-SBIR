"""Exact probability of a common noun-reporting event in two coupled exponential races."""

import torch


def participation(native, unit_parts, mass, variation, words):
    avg = (mass[:, :, None] * unit_parts).sum(1, keepdim=True)
    local = native[:, None, :] + variation[:, None, None] * (unit_parts - avg)
    probs = (100 * (local @ words.T)).softmax(2)
    mean = (mass[:, :, None] * probs).sum(1)
    second = (mass[:, :, None] * probs.square()).sum(1)
    return (mean.square() / second.clamp_min(1e-38)).clamp(0, 1)


def ordered_terms(query, gallery, rq, rg):
    # The unlisted names remain in each categorical race with their original total mass.
    ratio, order = (gallery / query[:, None, :]).sort(dim=2)
    qa = query[:, None, :].expand_as(gallery).gather(2, order)
    ga = gallery.gather(2, order)
    a = rq[:, None, :].expand_as(ga)
    return qa, ga, ratio, order, a, rg


def shared(terms, mode):
    q, g, ratio, order, a, b = terms
    if mode == "unit":
        rho = torch.ones_like(q)
    elif mode == "diffuse":
        rho = torch.minimum(a, b).gather(2, order)
    elif mode == "localized":
        rho = (1 - torch.maximum(a, b)).gather(2, order)
    elif mode.endswith("_constant") or mode.endswith("_wrong"):
        related = torch.minimum(a, b) if mode.startswith("diffuse") else 1 - torch.maximum(a, b)
        if mode.endswith("_constant"):
            rho = related.mean(2, keepdim=True).expand_as(q)
        else:
            rho = related.roll(related.shape[2] // 2, 2).gather(2, order)
    else:
        raise ValueError(mode)
    weighted = rho * q
    suffix = weighted.sum(2, keepdim=True) - weighted.cumsum(2)
    prefix = (rho * g).cumsum(2)
    denominator = (1 - prefix) + ratio * (1 - suffix)
    return ((rho * g) / denominator.clamp_min(1e-25)).sum(2)


def verify():
    # Independent closed form on all candidate pairs of a small, dense vocabulary.
    rng = torch.Generator().manual_seed(42)
    q = torch.rand((5, 9), generator=rng, dtype=torch.float64).softmax(1)[:, :6]
    g = torch.rand((7, 9), generator=rng, dtype=torch.float64).softmax(1)[None, :, :6].expand(5, -1, -1)
    rq = torch.rand(q.shape, generator=rng, dtype=q.dtype)
    rg = torch.rand(g.shape, generator=rng, dtype=q.dtype)
    rho = torch.minimum(rq[:, None], rg)
    x = q[:, None, :, None] * g[:, :, None, :]
    y = g[:, :, :, None] * q[:, None, None, :]
    den = q[:, None] + g - (rho[:, :, None, :] * torch.minimum(x, y)).sum(3)
    direct = (rho * q[:, None] * g / den).sum(2)
    out = shared(ordered_terms(q, g, rq, rg), "diffuse")
    err = float((out - direct).abs().max())
    assert err < 1e-12 and (out >= 0).all() and (out <= torch.minimum(q[:, None], g).sum(2)).all()
    return err
