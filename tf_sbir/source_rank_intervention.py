"""Post-hoc AP attribution by exchanging one designated source rank between two complete orders."""

import torch


def swap_rank(ordered, current, target):
    """Reinsert a specific row, preserving the order of all other items.

    'ordered' includes at least one extra item when measuring a partial ranking.
    The sentinel rank K means that the source is outside the first K results.
    """
    size = ordered.size(1)
    grid = torch.arange(size, device=ordered.device)[None].expand_as(ordered)
    later = (grid >= current[:, None]) & (grid < target[:, None])
    earlier = (grid > target[:, None]) & (grid <= current[:, None])
    idx = torch.where(grid == target[:, None], current[:, None], grid + later.long() - earlier.long())
    return ordered.gather(1, idx)


def positions(scores, source, cutoff):
    """Retain benchmark topk tie handling. Use the first unused maximum only as a next-row tie break."""
    x = ((scores+1)*.5).clamp(min=torch.finfo(scores.dtype).eps, max=1.)
    top = x.topk(cutoff, dim=1, sorted=True).indices
    match = top == source[:, None]
    inside = match.any(1)
    rank = torch.where(inside, match.int().argmax(1), cutoff)
    if cutoff == scores.shape[1]:
        assert inside.all()
    else:
        extra = x.scatter(1, top, -torch.inf).argmax(1)
        # If the source is outside, put that item into the sentinel slot.
        # Otherwise include the next unused candidate if it must move up.
        extra = torch.where(inside, extra, source)
        top = torch.cat([top, extra[:, None]], dim=1)
    return top, rank


def ap(ordered, labels, gallery, cutoff):
    hits = gallery[ordered[:, :cutoff]] == labels[:, None]
    ranks = torch.arange(1, cutoff+1, device=ordered.device).float()
    return ((hits.cumsum(1) / ranks)*hits).sum(1) / hits.sum(1).clamp_min(1)


def contrasts(before, after, sources, labels, gallery, cutoff):
    x, a = positions(before, sources, cutoff)
    y, b = positions(after, sources, cutoff)
    # A00, A10, A01, A11. Bits indicate changes to source rank and the non-source order.
    arms = (x, swap_rank(x, a, b), swap_rank(y, b, a), y)
    return torch.stack([ap(rows, labels, gallery, cutoff) for rows in arms], 1)
