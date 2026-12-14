"""Exact score null averaged over all permutations of the frozen visual reference scores."""

import torch
from torch.nn import functional as F

from tf_sbir.visual_word_choice import choice, reference

KEYS = ("original", "visual_only", "text_only", "together")


def tables(p, bank, visual, text):
    q = F.normalize(p.double(), p=1, dim=1)
    cond = reference(bank)
    a = choice(q, cond, visual)[1]-.5
    b = .5-choice(q, cond, text)[1]
    z = torch.stack((torch.zeros_like(q), a, b, a+b), 1)
    out = q[:, None, :]*(1+z)
    return q, z, out


def align(q, y, z, out, target):
    """Post-score diagnostic for all names, including inactive ones. No model inputs change."""
    y = y.double()
    w = q @ y.T
    positive = target.double()
    p = positive/positive.sum(1, keepdim=True)
    n = (1-positive)/(1-positive).sum(1, keepdim=True)
    assert w.min() > 0
    mu = q*(((p-n)/w) @ y)
    predicted = (z*mu[:, None, :]).sum(2)
    relative = (out @ y.T)/w[:, None, :]-1
    measured = (relative*(p-n)[:, None, :]).sum(2)
    log_margin = (torch.log1p(relative)*(p-n)[:, None, :]).sum(2)
    err = torch.stack(((measured-predicted).abs().max(), mu.sum(1).abs().max(),
                       (out.sum(2)-1).abs().max(), (relative[:, 1]+relative[:, 2]-relative[:, 3]).abs().max()))
    total = mu.abs().sum(1)/2
    positive_gain = (z*mu[:, None, :]).clamp_min(0).sum(2)
    negative_gain = (z*mu[:, None, :]).clamp_max(0).sum(2)
    return torch.stack((predicted, measured, log_margin, positive_gain, negative_gain), 2), total, err
