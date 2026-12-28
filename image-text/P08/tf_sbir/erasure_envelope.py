"""Exact diagnostic only. Compute the earliest open interval of success for two-score interpolation."""

import numpy as np


def dominated_windows(start, end, target):
    """Open intervals where each unrelated item defeats every positive.

    Each score is a line from start to end. A positive dominated at both
    endpoints cannot change the envelope. All original rows, including equal
    negatives, participate in every count. Coincident lines are ties.
    """
    p, q = start[target], end[target]
    a, b = start[~target], end[~target]
    order = np.lexsort((-q, -p))
    qmax = np.maximum.accumulate(q[order])
    useful = order[np.r_[True, qmax[1:] > qmax[:-1]]]
    begin, finish = np.zeros(len(a)), np.ones(len(a))
    for j in useful:
        left = a - p[j]
        right = b - q[j]
        dead = (left <= 0) & (right <= 0)
        begin[dead] = 1.
        inc = (left <= 0) & (right > 0)
        dec = (left > 0) & (right <= 0)
        begin[inc] = np.maximum(begin[inc], left[inc] / (left[inc] - right[inc]))
        finish[dec] = np.minimum(finish[dec], left[dec] / (left[dec] - right[dec]))
    valid = begin < finish
    return begin[valid], finish[valid], len(useful)


def intervals(start, end, target, k):
    """Only open intervals of positive width qualify. Isolated exact ties are excluded."""
    start, end = np.asarray(start, dtype=float), np.asarray(end, dtype=float)
    target = np.asarray(target, dtype=bool)
    begin, finish, retained = dominated_windows(start, end, target)
    # Sort the two event types together. Apply all simultaneous events together.
    edges, codes = np.unique(np.r_[0., 1., begin, finish], return_inverse=True)
    events = np.r_[0, 0, np.ones_like(begin), -np.ones_like(finish)]
    counts = np.bincount(codes, weights=events).cumsum()[:-1]
    assert counts.min() >= 0
    ok = counts < k
    if ok.any():
        first = int(np.argmax(ok))
        threshold = edges[first]
        probe = .5 * (edges[first] + edges[first + 1])
        test = (1 - probe) * start + probe * end
        achieved = (test[~target] > test[target].max()).sum()
        assert achieved < k or (edges[first + 1] - edges[first]) < 1e-11
    else:
        threshold = 1.
    ahead = lambda x: (x[~target] > x[target].max()).sum()
    return np.array([ahead(start), ahead(end), counts.min(), threshold, np.diff(edges)[ok].sum(),
                     int(np.count_nonzero(ok & np.r_[True, ~ok[:-1]])), retained], dtype=float)
