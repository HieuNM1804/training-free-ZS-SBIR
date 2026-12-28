"""Conditional noun agreement given an independently measured structural match."""

import torch


def maximal(p, r, chunk=768):
    """Maximum equality probability for categorical draws with fixed marginals.

    Explicit minima avoid cancellation in 1 - total variation for small overlaps.
    """
    return torch.cat([torch.minimum(p[:, None, :], block[None, :, :]).sum(-1)
                      for block in r.split(chunk)], dim=1)


def explained(first, second):
    """Both vectors are residualized, unit length within-image relation profiles."""
    return (first @ second.T).clamp(0, 1).square()


def conditional(independent, maximum, evidence):
    return independent+evidence*(maximum-independent)
