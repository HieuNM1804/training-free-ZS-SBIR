"""Evidence for each noun computed from the other words of the sketch and a fixed seen bank."""

import torch
from torch.nn import functional as F

NAMES = ("withheld", "inclusive", "permuted", "even", "odd", "frequency", "effective_size")


def statistics(photo):
    """For each proposed noun, condition the second word on excluding that noun.

    The diagonal is set to zero explicitly. Accumulate rare categories in double.
    Return two 601 by 601 tables even if the bank is much larger.
    """
    y = F.normalize(photo.double(), p=1, dim=1)
    count = len(y)
    denom = 1-y
    # Near a point mass, evaluate the residual sum without cancellation.
    bad = denom < 1e-7
    i, j = torch.where(bad)
    if i.numel():
        z = y[i].clone()
        z[torch.arange(len(i), device=y.device), j] = 0.
        denom[i, j] = z.sum(1)
    if (denom <= 0).any():
        raise ValueError("A reference has no support outside a single coordinate")
    weight = y/denom
    numerator = (weight.T @ y)/count
    numerator.fill_diagonal_(0.)
    mean = y.mean(0)
    # E[Y_v/(1-Y_w)] = E[Y_v] + E[Y_w Y_v/(1-Y_w)] for v != w.
    denominator = numerator+mean
    denominator.fill_diagonal_(0.)
    second = (y.T @ y)/count
    if (mean <= 0).any():
        raise ValueError("An unsupported word in the reference")
    return numerator, denominator, mean, second


def corroboration(p, tables):
    """Lift of a proposed noun on a seen photo given a match among other words."""
    x = p.double()
    num, den, mean, _ = tables
    joint = x @ num.T
    support = x @ den.T
    return torch.where(support>0, joint/support.clamp_min(1e-200)/mean, torch.ones_like(support))


def diagnostics(p, all_rows, even, odd):
    p = p.double()
    num, den, mean, second = all_rows
    inclusive = (p @ second)/(p @ mean)[:, None]/mean
    size = mean.square()/second.diag()
    # A cyclic shift within the other n-1 coordinates preserves the omitted slot.
    n = len(mean)
    cols = torch.arange(n, device=p.device)
    rows = cols[:, None]
    index = (cols-(cols>rows).long()+(n-1)//2) % (n-1)
    index = torch.where(cols==rows, rows, index+(index>=rows).long())
    perm = (num.gather(1, index), den.gather(1, index), mean, second)
    values = (corroboration(p, all_rows), inclusive, corroboration(p, perm), corroboration(p, even),
              corroboration(p, odd), mean.expand_as(p), size.expand_as(p))
    return torch.stack(values, -1).clamp_min(1e-200).log()


def direct(p, y, ids):
    """Slow explicit oracle for a small batch of selected nouns."""
    rest = []
    y = F.normalize(y.double(), p=1, dim=1)
    for idx, row in zip(ids, p.double(), strict=True):
        mask = torch.arange(y.shape[1], device=p.device) != idx
        cosupport = F.normalize(y[:, mask], p=1, dim=1) @ row[mask]
        before = y[:, idx].mean()
        rest.append(((y[:, idx]*cosupport).mean()/cosupport.mean())/before)
    return torch.stack(rest)
