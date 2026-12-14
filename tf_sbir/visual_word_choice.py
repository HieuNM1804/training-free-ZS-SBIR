"""Analytic competition between two possible nouns, judged on fixed seen photos."""

import torch
from torch.nn import functional as F

KEYS = ("original", "visual", "loser", "permuted", "text", "uniform", "first", "second")


def midrank(score, weights):
    """Mass strictly below plus half the mass at equality, for each reference.

    Multiple proposals may point to the same photo. Keep ties, including duplicate photos.
    """
    if score.shape != weights.shape or score.ndim != 2:
        raise ValueError("Need one score and one mass per reference")
    value, index = score.contiguous().sort(dim=1)
    prefix = F.pad(weights.double().gather(1, index).cumsum(1), (1, 0))
    lower = torch.searchsorted(value, score.contiguous(), right=False)
    upper = torch.searchsorted(value, score.contiguous(), right=True)
    return (prefix.gather(1, lower)+prefix.gather(1, upper))/2


def reference(y):
    """P(seen photo | word) for a uniform distribution on the fixed bank."""
    return y.double()/y.double().sum(0, keepdim=True).clamp_min(1e-200)


def choice(p, cond, score, uniform=False):
    """Closed form for the word retained when two independent proposals compete.

    A word with no bank support would use the uniform reference distribution.
    """
    q = F.normalize(p.double(), dim=1, p=1)
    cond = torch.where(cond.sum(0, keepdim=True)>0, cond, torch.full_like(cond, 1/len(cond)))
    base = q @ cond.T
    if uniform:
        base = torch.full_like(base, 1/len(cond))
    probability = midrank(score, base) @ cond
    retained = 2*q*probability
    return (F.normalize(retained, dim=1, p=1) if uniform else retained), probability


def outcomes(p, y, visual, text):
    q = F.normalize(p.double(), dim=1, p=1)
    cond = reference(y)
    primary, chance = choice(q, cond, visual)
    order = torch.randperm(len(y), generator=torch.Generator().manual_seed(42)).to(p.device)
    loss = 2*q-primary
    entries = dict(original=q, visual=primary, loser=loss, permuted=choice(q, cond, visual[:, order])[0],
                   text=choice(q, cond, text)[0], uniform=choice(q, cond, visual, True)[0],
                   first=choice(q, reference(y[::2]), visual[:, ::2])[0],
                   second=choice(q, reference(y[1::2]), visual[:, 1::2])[0])
    stack = torch.stack(list(entries.values()), 1)
    errors = torch.stack(((stack.sum(-1)-1).abs().max(), (-stack.min()).clamp_min(0.),
                          (q.square()-primary).clamp_min(0).max(),
                          (primary-(2*q-q.square())).clamp_min(0).max(),
                          (loss-choice(q, cond, -visual)[0]).abs().max()))
    totals = (stack-q[:, None, :]).abs().sum(2)/2
    changes = stack.argmax(2)!=q.argmax(1, keepdim=True)
    agreement = (entries["first"]-entries["second"]).abs().sum(1)/2
    return ({k: t.float() for k, t in entries.items()}, chance,
            torch.stack((totals, changes.double()), 2), agreement, errors)
