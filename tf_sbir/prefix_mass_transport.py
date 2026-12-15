"""Treat a decreasing mass profile as a mixture of uniform prefixes.

All calibration spectra are from the frozen unlabeled photo reference.
A discrete monotone coupling carries the reference prefix-size law through
the last patch write of a single image. No pair-level adaptation.
"""

import torch
from torch.nn import functional as F

from tf_sbir.reference_rank_spectrum import profile, assign


ARMS = ("native", "locked")
VARIANTS = ("base", "own", "reference", "prefix", "reverse", "rank")
KEYS = tuple(f"{arm}_{key}" for arm in ARMS for key in VARIANTS)


def descending(x):
    return F.normalize(x.double().sort(dim=-1, descending=True).values, p=1, dim=-1)


def indices(x):
    return torch.arange(1, x.shape[-1]+1, device=x.device, dtype=x.dtype)


def encode(p):
    """Map sorted word probabilities to the unique distribution on prefix sizes."""
    return (p-F.pad(p[..., 1:], (0, 1)))*indices(p)


def decode(weights):
    return (weights/indices(weights)).flip(-1).cumsum(-1).flip(-1)


def carry(before, after, prior, reverse=False):
    """Apply the quantile transition to a new prior without materializing a dense map.

    In an input CDF interval, the new quantile mass accumulates at the constant
    rate prior[k]/before[k]. Empty intervals receive no reference mass.
    """
    if before.ndim!=2 or after.shape!=before.shape:
        raise ValueError("Expected a row for each photo at both endpoints")
    a, b = [F.normalize(v.double(), p=1, dim=1) for v in (before, after)]
    if reverse:
        b = b.flip(1)
    x, y = a.cumsum(1), b.cumsum(1)
    x, y = x/x[:, -1:], y/y[:, -1:]
    widths = x.diff(dim=1, prepend=torch.zeros_like(x[:, :1]))
    # Ties may remove a prefix size. Restrict the reference to observed support.
    weights = prior.double()*(widths>0)
    weights = torch.where(weights.sum(1, keepdim=True)>0, weights, widths)
    weights = F.normalize(weights, p=1, dim=1)
    prev = F.pad(weights.cumsum(1), (1, 0))
    k = torch.searchsorted(x, y, right=False).clamp_max(x.shape[1]-1)
    left = F.pad(x, (1, 0)).gather(1, k)
    span = widths.gather(1, k)
    fraction = ((y-left)/torch.where(span>0, span, 1.)).clamp(0, 1)
    new = prev.gather(1, k)+fraction*weights.gather(1, k)
    new[:, -1] = 1.
    out = new.diff(dim=1, prepend=torch.zeros_like(new[:, :1])).clamp_min(0.)
    out = F.normalize(out, p=1, dim=1)
    return out.flip(1) if reverse else out


def conditions(photo, before, seen, seen_before):
    p, q = descending(before), descending(photo)
    ref = descending(seen_before).mean(0)
    a, b, h = encode(p), encode(q), encode(ref)
    changed = carry(a, b, h)
    reverse = carry(a, b, h, reverse=True)
    plain = descending(carry(p, q, ref))
    replay = (decode(carry(a, b, a))-q).abs().max()
    assert replay<1e-10 and (decode(b)-q).abs().max()<1e-10
    return dict(own=photo, reference=assign(photo, profile(seen)),
                prefix=assign(photo, decode(changed).to(photo)),
                reverse=assign(photo, decode(reverse).to(photo)),
                rank=assign(photo, plain.to(photo)))
