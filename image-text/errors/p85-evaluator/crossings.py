"""P85 evaluator. Compare completed KD scores for one sketch, using shared photo IDs."""
import numpy as np
from numba import njit


@njit(inline='always')
def _record(k, high, low, counts):
    # high wins under Z and loses under mixZ. It is relevant only for damage.
    if not (k[4, high] < k[4, low] and k[5, high] < k[5, low]
            and k[0, high] > k[0, low] and k[2, high] > k[2, low]
            and k[3, high] > k[3, low]):
        return
    counts[9] += 1
    code = 0
    for bit in range(3):
        wins = True
        for row in range(7 + 3 * bit, 10 + 3 * bit):
            if k[row, high] == k[row, low]:
                counts[8] += 1
                return
            if k[row, high] < k[row, low]:
                wins = False  # still check the remaining views for ties
        if wins:
            code |= 1 << bit
    counts[code] += 1


@njit
def _count(k, rel):
    out = np.zeros((2, 10), np.int64)
    pos = np.flatnonzero(rel)
    n = len(pos)
    if n == 0 or n == len(rel):
        return out
    pos = pos[np.argsort(k[1, pos])]
    z = k[1, pos]
    mix = k[6, pos]
    left_max = mix.copy()
    right_min = mix.copy()
    for i in range(1, n):
        left_max[i] = max(left_max[i-1], mix[i])
        right_min[n-i-1] = min(right_min[n-i], mix[n-i-1])

    for j in range(len(rel)):
        if rel[j]:
            continue
        m = k[6, j]
        split = np.searchsorted(z, k[1, j])
        # Prefix has strictly lower Z. Stop if no higher mixZ remains.
        i = split - 1
        while i >= 0 and left_max[i] > m:
            if mix[i] > m:
                _record(k, j, pos[i], out[1])
            i -= 1
        # Skip equal Z even when the gallery has large KD tie blocks.
        i = split
        if i < n and z[i] == k[1, j]:
            i = np.searchsorted(z, k[1, j], side='right')
        while i < n and right_min[i] < m:
            if mix[i] < m:
                _record(k, pos[i], j, out[0])
            i += 1
    return out


def measure(kd, rel):
    """Return int64 counts [damage, repair] x [masks 0..7, control tie, total].

    Rows are CLIP, Z, fewCLIP, manyCLIP, fewZ, manyZ, mixZ, followed by
    LL, SL, LS each in original, few, many order. Extra rows are ignored.
    Strictly larger KD wins. Mask bits 1, 2, 4 mark controls agreeing with
    the original Z order in all three views. A tie in any of the nine control
    rows replaces the mask. A tie in the first seven excludes the pair.
    """
    kd, rel = np.asarray(kd), np.asarray(rel)
    if (kd.ndim != 2 or kd.shape[0] < 16 or kd.dtype != np.float32
            or rel.shape != (kd.shape[1],) or rel.dtype != np.bool_):
        raise ValueError('expected float32 scores (>=16,N) and boolean relevance (N,)')
    k = np.ascontiguousarray(kd[:16])
    if not np.isfinite(k).all():
        raise ValueError('nonfinite KD score in first 16 rows')
    return _count(k, np.ascontiguousarray(rel))
