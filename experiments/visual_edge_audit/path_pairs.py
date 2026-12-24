"""P92 post-retrieval diagnostics. Never pass these data back to the scorer.

measure returns float64 [side, group, rank, gap, stat] = [3,4,3,3,16].
Sum within each query class before matching on rank and absolute CLIP gap.
Each cell stores counts and sums. Divide by n for mean deltas / rates.
Strict flips are fixes in the first two groups and harms in the last two.
Pre ties are excluded per side. Other intervention ties contribute to n and
margin deltas, never to strict flips. The pre flip is true by construction
on created/repaired groups and must not be used as evidence.
"""
import numpy as np

SIDES = ('Q', 'P', 'B')
MODES = ('path', 'pre', 'direct', 'b11', 'shuffle')
ROWS = ('CLIP',) + tuple(s+'_'+m for s in SIDES for m in MODES)
# Group order by (pre-MLP sign, CLIP sign), positive minus negative.
GROUPS = ('created', 'persistent', 'stable_correct', 'repaired')
RANK_EDGES = (200, 1000)  # one-based competition rank, inclusive upper bounds
GAP_EDGES = (1e-5, 1e-4)  # absolute cosine gap, inclusive upper bounds
STATS = ('n',) + tuple(k+'_'+m for k in ('delta','flip','tie') for m in MODES)
SHAPE = (len(SIDES), len(GROUPS), len(RANK_EDGES)+1, len(GAP_EDGES)+1, len(STATS))


def _neighbors(base, rel):
    """At most one unique nearest negative strictly above/below each positive."""
    p = np.flatnonzero(rel)
    neg = np.flatnonzero(~rel)
    neg = neg[base[neg].argsort()]
    scores, pos = base[neg], base[p]
    left = scores.searchsorted(pos, 'left')
    right = scores.searchsorted(pos, 'right')
    # Count all strictly higher gallery scores, including other positives.
    rank = 1 + base.size - right - np.sort(pos).searchsorted(pos, 'right')
    loc = np.concatenate((right, left-1))
    # Ambiguous closest negatives would otherwise depend on gallery order.
    equal = scores[1:] == scores[:-1]
    unique = np.ones(len(neg), dtype=bool)
    unique[1:] &= ~equal
    unique[:-1] &= ~equal
    keep = np.flatnonzero((loc >= 0) & (loc < neg.size))
    keep = keep[unique[loc[keep]]]
    i = keep % p.size
    return p[i], neg[loc[keep]], rank[i]

def measure(pred, rel):
    """One query. pred [16,N] cosine scores in ROWS order, rel [N] bool."""
    pred, rel = np.asarray(pred), np.asarray(rel)
    if pred.shape != (len(ROWS), rel.size) or rel.ndim != 1 or rel.dtype != np.bool_:
        raise ValueError('Expected scores [16,N] and boolean relevance [N]')
    if not np.isfinite(pred).all():
        raise ValueError('Nonfinite score')
    result = np.zeros(SHAPE, dtype=np.float64)
    p, n, rank = _neighbors(pred[0], rel)
    if not p.size:
        return result
    margins = pred[:, p].astype(np.float64) - pred[:, n]
    base = margins[0]
    correct = base > 0
    r = np.searchsorted(RANK_EDGES, rank)
    g = np.searchsorted(GAP_EDGES, np.abs(base))
    nr, ng = SHAPE[2:4]
    for output, side in zip(result, margins[1:].reshape(len(SIDES), len(MODES), -1)):
        pre = side[MODES.index('pre')]
        group = 2*correct + (pre < 0)
        used = pre != 0
        bins = ((group*nr+r)*ng+g)[used]
        cells = output.reshape(-1, len(STATS))
        cells[:, 0] = np.bincount(bins, minlength=len(cells))
        stats = np.concatenate((side-base, (side*base)<0, side==0))
        for column, values in zip(cells.T[1:], stats[:, used]):
            column[:] = np.bincount(bins, weights=values, minlength=len(cells))
    return result
