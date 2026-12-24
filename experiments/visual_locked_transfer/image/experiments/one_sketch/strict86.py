"""Evaluator only. Joint raw KD score comparisons for one completed query."""
import numpy as np


def measure(scores, rel):
    """Return int64 counts [positive ID order, CLIP sign, candidate sign].

    In each of rows 0 and 1, the positive loses (0), ties (1), or wins (2)
    against a negative. Larger scores win. Extra rows are ignored. Gallery
    offsets identify positives in the output but never break ties.
    """
    scores, rel = np.asarray(scores), np.asarray(rel)
    if (scores.ndim != 2 or scores.shape[0] < 2 or scores.dtype != np.float32
            or rel.shape != (scores.shape[1],) or rel.dtype != np.bool_):
        raise ValueError('expected float32 scores (>=2,N) and boolean relevance (N,)')
    if not np.isfinite(scores[:2]).all():
        raise ValueError('nonfinite KD score in CLIP or Z')
    pos = np.flatnonzero(rel)
    p, n = pos.size, rel.size - pos.size
    if not p or not n:
        return np.zeros((p, 3, 3), np.int64)

    clip, z = scores[:2]
    neg = np.flatnonzero(~rel)
    neg = neg[np.argsort(clip[neg])]
    x, y = clip[neg], z[neg]
    a, b = clip[pos], z[pos]
    cuts = np.stack((x.searchsorted(a), x.searchsorted(a, 'right')))

    # Bin negative candidate values by positive thresholds, preserving exact ties in
    # odd bins. One histogram per block of CLIP-sorted negatives lets each
    # prefix query scan at most one partial block, not the full gallery.
    levels, inv = np.unique(b, return_inverse=True)
    width = 2 * levels.size + 1
    slot = levels.searchsorted(y)
    bins = 2 * slot + (np.append(levels, np.float32(np.inf))[slot] == y)
    block = max(128, (n + 255) // 256)
    blocks = (n + block - 1) // block
    hist = np.bincount(bins + width * (np.arange(n) // block),
                       minlength=blocks * width).reshape(blocks, width)
    cdf = np.zeros((blocks + 1, width + 1), np.int64)
    hist.cumsum(0, dtype=np.int64, out=cdf[1:, 1:])
    cdf.cumsum(1, out=cdf)
    full, rem = divmod(cuts, block)
    offset = np.arange(block)
    partial = np.pad(y, (0, block))[full[..., None] * block + offset]
    valid = offset < rem[..., None]
    left = 2 * inv + 1
    below = cdf[full, left] + ((partial < b[:, None]) & valid).sum(-1)
    upto = cdf[full, left + 1] + ((partial <= b[:, None]) & valid).sum(-1)
    prefix = np.stack((cuts - upto, upto - below, below), axis=-1)
    lo, hi = cdf[-1, left], cdf[-1, left + 1]
    total = np.stack((n - hi, hi - lo, lo), axis=-1)
    # Prefixes end before and after the CLIP tie group respectively.
    return np.stack((total - prefix[1], prefix[1] - prefix[0], prefix[0]), axis=1)
