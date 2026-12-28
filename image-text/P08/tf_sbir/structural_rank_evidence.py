"""Rank of an independent candidate against fixed reference photos. Never ranks the test set."""

import torch


def rank(query, gallery, references):
    """0-based upper-tail rank, counting reference ties against the candidate."""
    values = query @ references.T
    observed = query @ gallery.T
    return len(references) - torch.searchsorted(values.sort(1).values, observed.contiguous())


def maximum_law(n, m):
    """Probability of r reference scores above the maximum of m independent draws.

    Under the continuous iid model, the pooled descending order has n reference
    slots and m contender slots uniformly interleaved. No distributional fit.
    """
    if n <= 0 or m < 1 or int(m) != m:
        raise ValueError("Expected a positive reference count and a positive integer draw count")
    r = torch.arange(n+1, dtype=torch.double)
    no_contender = (n-r)/(n+m-r)
    first = torch.cat([torch.ones(1, dtype=r.dtype), no_contender[:-1].cumprod(0)])
    return first*m/(n+m-r)


def log_evidence(n, m):
    """Rare-source versus broad-category mixture, with one source among m exchangeable slots."""
    law = maximum_law(n, m)
    ratio = (n+1)*law
    return torch.log1p((ratio-1.)/m)
