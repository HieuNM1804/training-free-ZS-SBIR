"""Marginalize rare structural evidence over the noun in the frozen lexical agreement."""

import torch


def reference_sizes(photo, words):
    # Expected number of seen photos sharing each latent noun plus the observation itself.
    return 1. + (100*(photo @ words.T)).softmax(1).double().sum(0)


def multipliers(n, sizes):
    """Lehmann alternative with real exponent >= 1; result is indexed by [exceedances, noun]."""
    if n <= 0 or sizes.ndim != 1 or not torch.isfinite(sizes).all() or (sizes < 1).any():
        raise ValueError("Expected n > 0 and a vector of exponents >= 1")
    m = sizes.double()[None]
    k = torch.arange(n, 0, -1, dtype=m.dtype, device=m.device)[:, None]
    recurrence = k/(k+m-1.)
    rest = torch.cat([torch.ones_like(m), recurrence.cumprod(0)], 0)
    prob = rest*(m/(n+m))
    assert (prob.sum(0)-1.).abs().max() < 1e-8
    return 1.+((n+1)*prob-1.)/m


def condition(q, g, ranks, table):
    """Expectation over the same latent noun, using only the query, each candidate and fixed tables."""
    assert table.shape[1] == q.shape[1] == g.shape[1]
    if table.shape[1] == 1:
        return (q @ g.T)*table[ranks, 0]
    res = torch.empty(ranks.shape, device=q.device, dtype=q.dtype)
    for i in range(0, len(q), 8):
        sl = slice(i, i+8)
        pair = q[sl, None, :]*g[None]
        res[sl] = (pair*table[ranks[sl]]).sum(2)
    return res
