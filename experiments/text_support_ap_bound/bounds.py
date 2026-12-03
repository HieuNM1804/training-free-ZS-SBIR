"""Rank and AP bounds for a fixed set of nonnegative text mixtures."""
import itertools

import torch


def count_dominance(anchors, relevant, margin):
    """Count strict and weight-independent constraints between positives and negatives."""
    positives = anchors[relevant]
    negatives = anchors[~relevant]
    negative_counts = torch.zeros(len(negatives), dtype=torch.int32, device=anchors.device)
    positive_counts = []
    for chunk in positives.split(64):
        upper = (negatives[None, :, :] > chunk[:, None, :] + margin).all(dim=-1)
        lower = (chunk[:, None, :] > negatives[None, :, :] + margin).all(dim=-1)
        positive_counts.append(upper.sum(dim=1, dtype=torch.int32))
        negative_counts += lower.sum(dim=0, dtype=torch.int32)
    return torch.cat(positive_counts), negative_counts


def metrics_upper_bound(dominating_negatives, dominating_positives, ap_k, precision_k):
    """Relax a joint ranking to necessary inequalities for each positive rank."""
    lower_ranks = dominating_negatives.sort().values.double()
    orders = torch.arange(1, len(lower_ranks) + 1, dtype=torch.double, device=lower_ranks.device)
    lower_ranks += orders
    optimistic_precision = orders / lower_ranks

    def counts_feasible(cutoff):
        cutoff = min(cutoff, len(dominating_negatives) + len(dominating_positives))
        possible_negatives = torch.searchsorted(dominating_positives.sort().values, orders.to(torch.int32), right=True)
        return (lower_ranks <= cutoff) & (cutoff - orders <= possible_negatives)

    allowed_p = counts_feasible(precision_k)
    max_positives = torch.where(allowed_p, orders, 0).max()
    if ap_k:
        allowed_ap = counts_feasible(ap_k)
        optimistic_ap = optimistic_precision.cumsum(0) / orders
        ap_bound = torch.where(allowed_ap, optimistic_ap, 0).max()
    else:
        ap_bound = optimistic_precision.mean()
    return torch.stack((ap_bound, max_positives / precision_k, lower_ranks[0], max_positives))


def verify_small_rankings():
    generator = torch.Generator().manual_seed(137)
    checked = 0
    for _ in range(12):
        scores = torch.randint(0, 6, (6, 3), generator=generator).double()
        relevance = torch.tensor([True, False, True, False, False, True])
        pos, neg = count_dominance(scores, relevance, 0)
        constraints = (scores[:, None, :] > scores[None, :, :]).all(-1)
        for cutoff in [2, 4, 6]:
            full = metrics_upper_bound(pos, neg, 0, cutoff)
            truncated = metrics_upper_bound(pos, neg, cutoff, cutoff)
            for ordering in itertools.permutations(range(len(scores))):
                rank = torch.tensor(ordering).argsort()
                if (constraints & (rank[:, None] > rank[None, :])).any():
                    continue
                targets = relevance[list(ordering)]
                precision = targets.cumsum(0) / torch.arange(1, len(targets) + 1, dtype=torch.double)
                selected = targets[:cutoff]
                assert float(precision[targets].mean()) <= float(full[0]) + 1e-12
                if selected.any():
                    assert float(precision[:cutoff][selected].mean()) <= float(truncated[0]) + 1e-12
                assert float(selected.double().mean()) <= float(truncated[1]) + 1e-12
                checked += 1
    return checked
