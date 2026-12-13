"""Exact random assignment moments for a nonnegative diagnostic lexical multiplier."""

import torch


def moments(geometry, lexical, threshold):
    """Number of false pairs g_i w_{pi(i)} strictly above a fixed positive-set maximum.

    pi is a uniform permutation of *rows* within a single distractor class.
    For nonnegative thresholds the eligibility sets are upper tails of w.
    For negative thresholds they are lower tails, plus whole rows, so the
    intersection size for any two rows is the smaller of their two counts.
    """
    n = geometry.shape[-1]
    assert n > 0 and geometry.shape == lexical.shape
    a, w, t = geometry.double(), lexical.double(), threshold.double().reshape(-1, 1)
    ordered = w.sort(dim=1).values
    cut = t / torch.where(a == 0, torch.ones_like(a), a)
    larger = n - torch.searchsorted(ordered, cut, right=True)
    smaller = torch.searchsorted(ordered, cut)
    counts = torch.where(a > 0, larger, torch.where(a < 0, smaller, n * (t < 0).long()))
    c = counts.sort(1).values.double()
    total = c.sum(1)
    mean = total / n
    if n == 1:
        return mean, torch.zeros_like(mean)
    intersections = 2 * (c * torch.arange(n - 1, -1, -1, device=c.device)).sum(1)
    second = (total.square() - c.square().sum(1) - intersections) / (n * (n - 1))
    variance = mean + second - mean.square()
    return mean, variance.clamp_min(0.)


def lower_bound(mu, variance, cutoff):
    """One-sided Chebyshev bound on P[N < cutoff]."""
    distance = (cutoff - mu).clamp_min(0)
    return distance.square() / (distance.square() + variance).clamp_min(1e-30)
