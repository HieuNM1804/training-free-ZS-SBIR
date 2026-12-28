"""Post-ranking diagnostics invariant to row scale, or to all monotone row transforms."""

import torch
from torch.nn import functional as F

from tf_sbir.paired_angle_factors import describe, factors, rotate


MODES = ("embedding", "scores", "ranks", "within_ranks")


def midranks(table):
    """Ascending centered ranks. Equal scores receive the mean of their occupied positions."""
    value, order = torch.sort(table, dim=1)
    new = value[:, 1:] != value[:, :-1]
    where = torch.arange(table.shape[1], device=table.device, dtype=torch.int32)
    start = torch.where(F.pad(new, (1, 0), value=True), where, 0).cummax(1).values
    end = torch.where(F.pad(new, (0, 1), value=True), where, table.shape[1]-1)
    end = end.flip(1).cummin(1).values.flip(1)
    centered = (start+end-(table.shape[1]-1)).double()*.5
    return torch.empty_like(centered).scatter_(1, order, centered)


def measures(table, src, vectors=None):
    """table has all photos as columns, or only the class after scoring. src indexes columns."""
    if vectors is None:
        vectors = F.normalize(table, dim=-1)
        table = vectors
    subset = table[:, src]
    left = subset.diagonal()[:, None]-subset
    right = left.T
    state = factors(vectors @ vectors.T, left, right)
    direct = describe(state, left, right)
    return state, direct


def reduce_columns(signal, include):
    z = torch.stack(signal, -1)
    return torch.cat((include.sum().reshape(1).double(),
                      (z*include[:, :, None]).sum((0, 1), dtype=torch.float64)))


def summarize(tables, src, gallery_in_class, edges):
    """Process a single query class only after all candidate scores are available."""
    mask = src[:, None] != src[None]
    rel = gallery_in_class.long().cumsum(0)[src]-1
    if not gallery_in_class[src].all():
        raise ValueError("Sources must belong to the query class")
    out = {}
    for mode in MODES:
        states = {}
        for key, (table, vector) in tables.items():
            if mode == "embedding":
                if vector is None:
                    continue
                info = measures(table, src, vector)
            elif mode == "scores":
                info = measures(table-table.mean(-1, keepdim=True), src)
            elif mode == "ranks":
                info = measures(midranks(table), src)
            else:
                info = measures(midranks(table[:, gallery_in_class]), rel)
            states[key] = info
            out[mode+"__"+key] = reduce_columns(info[1], mask)
        for x, y in edges:
            if x not in states or y not in states:
                continue
            a, before = states[x]
            b, after = states[y]
            signal = (*before[:3], *rotate(b, a), *rotate(a, b), *after[:3])
            out[mode+"__"+x+"__"+y] = reduce_columns(signal, mask & a[-1] & b[-1])
    return out
