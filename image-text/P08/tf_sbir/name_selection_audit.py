"""Measure opponent-selection effects on already scored source comparisons."""

import torch

METHODS = ("base", "whole", "uniform", "whole_centered", "conditional", "centered", "outside")
GROUPS = ("all", "different", "redraw", "self")


def donors(score, source, k):
    """Represent top k after excluding a target, averaging ties including copied files.

    For each donor d, M is its top-k mask before exclusion. A removed target's
    weight is redistributed over the tie group at rank k+1. If it belongs to
    that group, adjust the denominator. The value at the target is always set
    to zero by the caller, so it need not be subtracted explicitly.
    """
    assert 0<k<score.shape[1]
    cut = score.topk(k+1, dim=1).values
    t, next_t = cut[:, k-1:k], cut[:, k:k+1]
    greater = score>t
    tied = score==t
    extra = (k-greater.sum(1, keepdim=True)).double()
    n = tied.sum(1, keepdim=True)
    m = greater.double()+tied*(extra/n)
    next_set = score==next_t
    replacement = next_set.double()/next_set.sum(1, keepdim=True)
    target = score[:, source]
    # When t == next_t at least two entries are tied there.
    scale = (target>next_t).double()
    scale += ((target==t)&(t==next_t))*(extra/(n-1).clamp_min(1))
    return m, replacement, scale


def selected(values, source, masks, k):
    """Rows are target sketches and columns are donor rankings."""
    main, tail, factor = masks
    values = values.double().scatter(1, source[:, None], 0.)
    return (values@main.T+(values@tail.T)*factor.T)/k


def evaluate(base, tables, source, k):
    """Keep target scores fixed as opponents change. Donors never change a score."""
    assert len(base)==len(source) and base.shape[1]>k
    masks = donors(base, source, k)
    n = len(source)
    same = source[:, None]==source[None]
    redraw = same & ~torch.eye(n, device=base.device, dtype=torch.bool)
    counts = torch.stack(((~same).sum(1), redraw.sum(1)), dim=1)
    def summary(score):
        x = ((score.gather(1, source[:, None])-score).sign()+1).double()/2
        d = selected(x, source, masks, k)
        overall = (x.sum(1)-.5)/(x.shape[1]-1)
        def average(which):
            return (d*which).sum(1)/which.sum(1).clamp_min(1)
        return torch.stack((overall, average(~same), average(redraw), d.diagonal()), 1)
    measure = torch.stack([summary(x) for x in tables], 2)
    assert measure.isfinite().all() and measure.min()>=-1e-9 and measure.max()<=1+1e-9
    return counts, measure
