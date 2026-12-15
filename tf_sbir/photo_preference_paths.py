"""Counterfactuals of the last photo message into the skip and MLP inputs."""

import torch
from torch.nn import functional as F

from tf_sbir.photo_preference_depth import weights, donors, overlap

CORNERS = ("00", "10", "01", "11")
EDGES = (("00", "10"), ("01", "11"), ("00", "01"), ("10", "11"))
KEYS = CORNERS+tuple(x+y for a, b in EDGES for x, y in ((a, b), (b, a)))
METRICS = ("repeat", "cross_locked", "same_locked", "source", "donor", "source_minus_donor",
           "selected_final_A", "cross_G", "cross_W")


def readouts(c, state, out0, out1, read, words):
    """Change two summands while keeping the MLP values at genuine endpoints."""
    change = state-c
    return torch.stack([100*(F.normalize(read(z))@words.T)
                        for z in (out0, out0+change, out1-change, out1)], dim=1)


def distributions(probs):
    """First half of a hybrid key specifies order. The second specifies sorted masses."""
    if probs.ndim!=3 or probs.shape[1]!=len(CORNERS):
        raise ValueError("Expected image by corner by word")
    out = dict(zip(CORNERS, probs.unbind(1), strict=True))
    ranks, mass = {}, {}
    for k, p in out.items():
        mass[k], ranks[k] = p.sort(dim=1, descending=True, stable=True)
    for tag in KEYS[4:]:
        out[tag] = torch.empty_like(probs[:, 0]).scatter_(1, ranks[tag[:2]], mass[tag[2:]])
    return out


def components(items):
    """Two-order contribution along each edge. Average parallel edges."""
    result = []
    for a, b in EDGES:
        order = ((items[b+a]-items[a])+(items[b]-items[a+b]))/2
        mass = ((items[a+b]-items[a])+(items[b]-items[b+a]))/2
        result.append((order, mass))
    return tuple((result[i][j]+result[i+1][j])/2 for i in (0, 2) for j in (0, 1))


def preference(tables, src, affinity, geometry, word, k):
    """Class and source labels are used only here, after computing the rankings."""
    sizes = len(src)-torch.bincount(src)[src]
    fixed = weights(tables["11"], k)
    base = donors(fixed, src)
    g, w = (donors(weights(t, k), src) for t in (geometry, word))
    def measure(table):
        p = weights(table, k)
        d = donors(p, src)
        hits = p.gather(1, src[:, None]).mean()
        other = (d.gather(1, src[:, None])[:, 0]/sizes).mean()
        shift = (p@affinity[:, -1]).mean()/k-affinity[:, -1].mean()
        return torch.stack((overlap(p, d, sizes, k), overlap(p, base, sizes, k),
                            overlap(p, fixed, torch.ones_like(sizes), k), hits, other, hits-other, shift,
                            overlap(p, g, sizes, k), overlap(p, w, sizes, k)))
    exposure = (fixed.mean(0)/k-1/fixed.shape[1])@affinity
    return torch.stack([measure(tables[key]) for key in KEYS]), exposure, sizes.sum()
