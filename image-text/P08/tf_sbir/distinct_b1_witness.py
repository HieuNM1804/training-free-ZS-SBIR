"""Condition B1 on which public noun has already supplied a sketch–photo agreement."""

import torch
from torch.nn import functional as F


def components(logits, k, beta, atoms):
    values, ids = logits.topk(k, dim=1)
    p = torch.zeros_like(logits).scatter_(1, ids, (beta * values).softmax(1)).float()
    z = p @ atoms
    dot = z @ atoms.T
    length = z.square().sum(1, keepdim=True)
    norm = atoms.square().sum(1)[None]
    return p, z, dot, length, norm


def lexical_text(lex, gallery_p, gallery_h, one, rep, mode, wrong=False):
    p, z, za, zz, aa = rep
    if mode == "independent":
        return (lex @ gallery_p.T) * (F.normalize(z) @ gallery_h.T)
    if mode == "omit":
        amount = p
    elif mode == "orthogonal":
        amount = za / aa
    else:
        raise ValueError(mode)
    residual = (zz - 2 * amount * za + amount.square() * aa).clamp_min(1e-16).sqrt()
    inverse = residual.reciprocal()
    # Only the noun whose contribution is withheld is reassigned in the negative control.
    if wrong:
        inverse, amount, one = inverse.roll(301, 1), amount.roll(301, 1), one.roll(301, 1)
    return ((lex * inverse) @ gallery_p.T) * (z @ gallery_h.T) - ((lex * inverse * amount) @ (gallery_p * one).T)


def explicit(lex, gallery_p, gallery_h, atoms, rep, mode):
    p, z, za, _, aa = rep
    if mode == "independent":
        amount = torch.zeros_like(p)
    else:
        amount = p if mode == "omit" else za / aa
    per = F.normalize(z[:, None, :] - amount[:, :, None] * atoms[None], dim=2)
    return torch.einsum("qc,gc,qcd,gd->qg", lex, gallery_p, per, gallery_h)
