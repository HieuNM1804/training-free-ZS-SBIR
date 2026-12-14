"""Geometry of two unit sketch queries against two photos, for post-score diagnostics only."""

from math import pi

import torch
from torch.nn import functional as F

from tf_sbir.paired_domain_geometry import win

METRICS = ("both", "reverse", "collision", "one", "assignment", "half_angle_deg",
           "threshold_deg", "no_projection", "undefined_axis")
CROSS = ("old", "spread_only", "orientation_only", "new")
EVENTS = ("both", "reverse", "collision")


def factors(cosine, left, right):
    """The photo difference needs no normalization. Its length cancels.

    Unit q_i and q_j have orthogonal sum and difference. Resolve p_i-p_j along
    their normalized directions. Across methods change the angle between the
    two sketches, keeping the original two directions, or vice versa.
    """
    sine = ((1-cosine.clamp(-1, 1))*.5).sqrt()
    cosine_half = ((1+cosine.clamp(-1, 1))*.5).sqrt()
    m, d = (left+right)*.5, (left-right)*.5
    valid = (sine > 1e-7) & (cosine_half > 1e-7)
    # A vanishing axis has no data-defined direction. Keep the original observations
    # and condition only the angle-exchange analysis on both axes being defined.
    a = m/sine.clamp_min(1e-7)
    b = d/cosine_half.clamp_min(1e-7)
    return sine, cosine_half, a, b, valid


def events(left, right):
    x, y = win(left), win(right)
    return x*y, (1-x)*(1-y), x+y-2*x*y


def describe(state, left, right):
    s, c, a, b, valid = state
    alpha = torch.atan2(s, c)*(180/pi)
    flat = a.eq(0) & b.eq(0)
    # Undefined thresholds are reported with their own counts and zero numerator.
    threshold = torch.where(valid & ~flat, torch.atan2(b.abs(), a.abs())*(180/pi), 0.)
    return (*events(left, right), win(left), win(left+right), alpha, threshold,
            (flat & valid).float(), (~valid).float())


def rotate(spread, direction):
    s, c = spread[:2]
    a, b = direction[2:4]
    x, y = s*a, c*b
    return events(x+y, x-y)


def analyze(features, sources, labels, edges, batch=128):
    """Process ordered pairs in query blocks. Do not alter the retrieval scores."""
    unique, idx = torch.unique(sources, return_inverse=True)
    packed = {}
    for tag, (q, g) in features.items():
        q = F.normalize(q.double(), dim=-1)
        y = F.normalize(g[unique].double(), dim=-1)
        scores = q @ y.T
        packed[tag] = q, scores, scores.gather(1, idx[:, None])[:, 0]
    n = len(idx)
    out = {}
    device = idx.device
    for i in range(0, n, batch):
        sl = slice(i, i+batch)
        same = labels[sl, None] == labels[None]
        distinct = idx[sl, None] != idx[None]
        masks = torch.stack([same & distinct, ~same & distinct], 1).double()

        def save(key, cols, mask):
            size = mask.sum(-1)
            if key not in out:
                out[key] = torch.empty((n, 2, len(cols)+1), device=device, dtype=torch.float64)
            out[key][sl, :, 0] = size
            out[key][sl, :, 1:] = (mask @ torch.stack(cols, -1).double())/size.clamp_min(1)[:, :, None]

        states, observed = {}, {}
        for key, (q, scores, own) in packed.items():
            left = own[sl, None]-scores[sl][:, idx]
            right = own[None]-scores[:, idx[sl]].T
            state = factors(q[sl] @ q.T, left, right)
            stats = describe(state, left, right)
            save(key, stats, masks)
            states[key], observed[key] = state, stats[:3]
        for x, y in edges:
            valid = states[x][-1] & states[y][-1]
            change = (*observed[x], *rotate(states[y], states[x]),
                      *rotate(states[x], states[y]), *observed[y])
            save(x+"__"+y, change, masks*valid[:, None])
    return out
