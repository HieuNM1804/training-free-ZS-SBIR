"""Exact AP decomposition at the same official positive-rank order statistics."""

import torch

COLUMNS = ("interior", "enter_exit", "denominator", "delta", "fixed_denominator",
           "gain", "loss", "positives", "top_pos", "top_neg", "head_log", "all_log",
           "both_flip", "original_ap", "updated_ap")


def positions(similarity, labels, gallery, cutoff, max_positive):
    """Same float32 CPU transform and topk as in the official torchmetrics replay."""
    x = similarity.cpu()
    assert x.dtype == torch.float32
    z = ((x+1.)*.5).clamp(min=torch.finfo(x.dtype).eps, max=1.)
    length = cutoff or len(gallery)
    order = z.topk(length, dim=1).indices
    hits = gallery[order].eq(labels[:, None])
    rank = torch.arange(1, length+1, dtype=torch.long).expand_as(hits)
    width = min(length, max_positive)
    r = rank.masked_fill(~hits, length+1).topk(width, largest=False, sorted=True).values
    active = r<=length
    j = torch.arange(1, width+1, dtype=torch.double)
    precision = (j/r)*active
    count = active.sum(1)
    denominator = 1/count.double().clamp_min(1)
    return r, active, precision, count, denominator


def split(before, after, total, cutoff):
    a, use, u, na, ia = before
    b, take, v, nb, ib = after
    j = torch.arange(1, a.shape[1]+1, dtype=torch.double)
    both = use & take
    weight = (ia+ib)/2
    # R_j = j + number of negatives ahead of positive j in that ordering.
    by_rank = (j*(a-b)/(a.double()*b))*both*weight[:, None]
    interior = by_rank.sum(1)
    edge = ((v-u)*~both).sum(1)*weight
    denom = ((v+u).sum(1)/2)*(ib-ia)
    old, new = u.sum(1)*ia, v.sum(1)*ib
    delta = new-old
    fixed = (v-u).sum(1)/total.clamp_max(cutoff or int(total.max()))
    gain = by_rank.clamp_min(0.).sum(1)
    loss = by_rank.clamp_max(0.).sum(1)
    assert (interior+edge+denom-delta).abs().max()<1e-11
    return (interior, edge, denom, delta, fixed, gain, loss, nb-na), (old, new)


def evidence(initial_score, labels, gallery, k, contrast):
    """Evaluate log W change among the k strongest positives and k strongest negatives separately.

    For classes with fewer than k examples, use all positives. Membership is frozen at the baseline.
    """
    pos = gallery[None]==labels[:, None]
    score = initial_score.cpu()
    difference = contrast.cpu()
    def average(mask, head=False):
        if head:
            best = score.masked_fill(~mask, -torch.inf).topk(k, dim=1).indices
            mask = mask & torch.zeros_like(mask).scatter_(1, best, True)
        return (difference*mask).sum(1)/mask.sum(1)
    gp, gn = average(pos, True), average(~pos, True)
    return gp, gn, gp-gn, average(pos)-average(~pos)
