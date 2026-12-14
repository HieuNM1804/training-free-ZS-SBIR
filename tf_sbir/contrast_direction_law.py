"""Directional nulls for a fixed sketch or photo. All spectra are within one image."""

from functools import lru_cache

import numpy as np
import torch


@lru_cache(maxsize=8)
def nodes(order, device):
    z, w = np.polynomial.legendre.leggauss(order)
    t = (z+1)/2
    # x=(t/(1-t))^2. Include dx/dt, the interval change and the factor 1/2.
    return (torch.as_tensor((t/(1-t))**2, device=device)[:, None],
            torch.as_tensor(w*t/(2*(1-t)**3), device=device)[:, None])


def angular(values, order=64):
    """Proposition 3 of Dürre, Tyler and Vogel (2016), for a trace-one shape."""
    x, weights = nodes(order, values.device)
    terms = torch.log1p(values.unsqueeze(-2)*x)
    density = (-.5*terms.sum(-1, keepdim=True)).exp()
    return values*(weights*density*(-terms).exp()).sum(-2)


def law(gram, u, replay=False):
    """Expected fraction under a spherical input direction and the ratio of expectations."""
    values, axes = torch.linalg.eigh(gram.double())
    values = values.clamp_min(0.)
    values = values/values.sum(-1, keepdim=True).clamp_min(1e-30)
    coefficients = (axes.transpose(-1, -2) @ u[:, None, :, None]).squeeze(-1).square()
    signs = angular(values)
    error = (signs.sum(-1)-1.).abs().max()
    if replay:
        error = torch.maximum(error, (signs-angular(values, 128)).abs().max())
    return ((signs*coefficients).sum(-1).mean(-1),
            (values*coefficients).sum(-1).mean(-1), error)


def analyze(u, patches, keys, query, gain, shift, replay=False):
    """Stages from patch geometry to the actual CLS move, retaining the same spatial contrast."""
    patches = patches.double()-patches.double().mean(1, keepdim=True)
    keys = keys.double()-keys.double().mean(2, keepdim=True)
    q = query.double()
    scaled = q*gain.double()
    scaled = scaled-scaled.mean(-1, keepdim=True)
    def qgram(weights):
        return keys @ (weights @ weights.transpose(-1, -2)) @ keys.transpose(-1, -2)
    grams = ((patches @ patches.transpose(-1, -2))[:, None],
             keys @ keys.transpose(-1, -2), qgram(q), qgram(scaled))
    expected, ratios, errors = zip(*(law(g, u.double(), replay) for g in grams), strict=True)
    logits = (keys @ torch.einsum("hrd,nd->nhr", q, shift.double()).unsqueeze(-1)).squeeze(-1)
    actual = ((logits*u[:, None]).sum(-1).square()/logits.square().sum(-1).clamp_min(1e-30)).mean(-1)
    return torch.stack((*expected, actual, *ratios), dim=-1), torch.stack(errors)
