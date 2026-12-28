"""Lexical likelihood and its maximum under permutations of noun identities.

The ratio is recos (Ai, arXiv:2602.05266, definition 4) on positive vectors.
"""

import torch


def parts(sketch, photo):
    p = sketch.sort(dim=-1, descending=True).values
    y = photo.sort(dim=-1, descending=True).values
    mass = p @ y.T
    upper = sketch.norm(dim=1, keepdim=True)*photo.norm(dim=1)
    same = sketch @ photo.T
    return same, mass, upper


def factors(geometry, sketch, photo):
    same, mass, upper = parts(sketch, photo)
    out = dict(base=geometry, capacity=geometry*mass, recos=geometry*(same/mass),
               original=geometry*same, cosine=geometry*(same/upper),
               norm=geometry*upper)
    # Both factorizations include all noun probabilities and preserve sign.
    residual = torch.stack([(out["original"]-out["recos"]*mass).abs().max(),
                            (out["original"]-out["cosine"]*upper).abs().max(),
                            (same-mass).clamp_min(0).max(), (mass-upper).clamp_min(0).max()])
    return out, residual
