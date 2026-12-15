"""Corroborate each lexical match with a conditional residual from the other names."""

from typing import NamedTuple

import torch
from torch.nn import functional as F

from tf_sbir.residual_word_exchange import planes


KEYS = ("original", "outside", "whole", "conditional", "centered", "wrong_plane",
        "wrong_names", "reverse", "geometry")


class Codes(NamedTuple):
    mass: torch.Tensor
    root: torch.Tensor
    pivot: torch.Tensor
    tail: torch.Tensor
    weight: torch.Tensor
    constant: torch.Tensor
    text: torch.Tensor
    control: torch.Tensor


def shuffled_frame(basis):
    """Reassign the two directions together on the complement of each held-out noun."""
    n = basis.shape[0]
    index = torch.arange(n, device=basis.device)
    keep = index.expand(n, -1)[index[:, None]!=index[None]].view(n, n-1)
    src = keep.roll((n-1)//2, 1)
    return torch.zeros_like(basis).scatter(2, keep[:, None].expand(-1, 2, -1),
                                           basis.gather(2, src[:, None].expand(-1, 2, -1)))


def codes(mass, frame, wrong, context=None):
    """Per-image quantities. A point mass emits zero additional evidence for its only word."""
    mass = F.normalize(mass.double(), p=1)
    p = mass if context is None else F.normalize(context.double(), p=1)
    n = p.shape[1]
    pivot = p.argmax(1, keepdim=True)
    def excluding(t):
        # Only the largest entry can cancel the sum to working precision.
        return (t.sum(1, keepdim=True)-t).scatter(1, pivot, t.scatter(1, pivot, 0.).sum(1, keepdim=True))
    root = p.sqrt()
    tail = F.normalize(root.scatter(1, pivot, 0.), dim=1, eps=torch.finfo(torch.double).tiny)
    d = excluding(p).sqrt()
    weight = mass/torch.where(d>0, d, 1.)
    weight = weight.masked_fill(d==0, 0.)
    constant = weight*excluding(root)/(n-1)**.5
    def axes(u):
        proj = root@u.reshape(n*2, n).T
        return (proj.view(-1, n, 2)*weight[..., None]).flatten(1)
    return Codes(mass, root, pivot.squeeze(1), tail, weight, constant, axes(frame), axes(wrong))


def agreements(a, b):
    """Weighted conditional root overlap in O(B*M*V), avoiding subtractive cancellation.

    Remove one pivot from each factor prior to forming the difference of products.
    Add back each of those word contributions directly, counting a shared pivot once.
    """
    x = a.weight.scatter(1, a.pivot[:, None], 0.)
    z = b.weight.scatter(1, b.pivot[:, None], 0.)
    whole = a.root@b.root.T
    rest = whole*(x@z.T) - (x*a.root)@(z*b.root).T
    u = a.mass.gather(1, a.pivot[:, None])
    v = b.mass.gather(1, b.pivot[:, None])
    row = u*(a.tail@b.root.T)*b.weight[:, a.pivot].T
    col = v.T*(a.root@b.tail.T)*x[:, b.pivot]
    conditional = rest+row+col
    centered = conditional-a.constant@b.constant.T
    outside = centered-a.text@b.text.T
    wrong = centered-a.control@b.control.T
    return conditional, centered, outside, wrong


def scores(a, b, mixed, base):
    """Each correction is relative to the identical locked score.

    Multiplication by 1+e uses the largest universal linear coefficient that
    preserves non-negativity given just |e|<=1. No per-split normalization.
    """
    mass = a.mass@b.mass.T
    cond, centered, outside, wrong = agreements(a, b)
    mismatched = agreements(a, mixed)[2]
    whole = a.root@b.root.T-a.root.sum(1, keepdim=True)*b.root.sum(1)/a.root.shape[1]
    m = mass.clamp_min(torch.finfo(torch.double).tiny)
    ratios = (outside/m, whole, cond/m, centered/m, wrong/m, mismatched/m, -outside/m)
    assert all(r.isfinite().all() and r.abs().max()<=1+1e-8 for r in ratios)
    out = {"original": base}
    out.update({k:(base*(1+r)).float() for k, r in zip(KEYS[1:-1], ratios, strict=True)})
    return out
