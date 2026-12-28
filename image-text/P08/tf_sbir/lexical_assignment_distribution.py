"""Hit-number distribution for a nested eligibility matrix, without alternating sums."""

import numpy as np


def all_eligible(counts):
    """P[every assigned column is eligible] for batches of nested row sets."""
    n = counts.shape[-1]
    j = np.arange(n)
    remaining = np.maximum(np.sort(counts, axis=-1) - j, 0)
    return np.prod(remaining / (n - j), axis=-1)


def probabilities(counts, cutoff):
    """Return P[X = j], j < cutoff, under a uniform permutation.

    Let c be the ordered sizes of the eligible sets and d_i = c_i - i + 1.
    For misses the generating polynomial is
        (1-z)^(n+1) sum_{m>=0} z^m prod_i (m+d_i) / n!.
    Each new factor gives two transitions. Order nonpositive factors down
    from zero, then positive factors up from one to keep both nonnegative.
    This function uses only numpy and can also be compiled with numba.njit.
    """
    n = len(counts)
    out = np.zeros(cutoff, dtype=np.float64)
    if not n:
        out[0] = 1.
        return out
    c = np.sort(counts)
    if c[0] == c[-1]:
        if c[0] < cutoff:
            out[c[0]] = 1.
        return out
    # A union of full and empty rows has a deterministic hit count.
    if not np.any((c != 0) & (c != n)):
        j = np.sum(c == n)
        if j < cutoff:
            out[j] = 1.
        return out
    d = np.sort(c - np.arange(n))
    positive = np.searchsorted(d, 1)
    out[0] = 1.
    low, high = 0, 0
    for j in range(n):
        v = d[positive - j - 1] if j < positive else d[j]
        # At this step j factors have already been inserted.
        assert 1 + low - v >= 0 and j - high + v >= 0
        extend = j - high + v > 0
        shift = 1 + low - v == 0
        for r in range(min(high + 1, cutoff - 1), low - 1, -1):
            same = out[r] * (r + 1 - v) if r <= high else 0.
            inc = out[r-1] * (j - r + 1 + v) if r > low else 0.
            out[r] = (same + inc) / (j + 1)
        if extend:
            high += 1
        if shift:
            low += 1
        if low >= cutoff:
            break
    return out
