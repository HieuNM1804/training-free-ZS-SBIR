"""Distinguish pooling across patch positions from geometric agreement with one B1 distribution."""

import torch
from torch.nn import functional as F


def unit(p):
    return F.normalize(p, p=1, dim=-1)


def restore_order(scores, profile):
    return torch.zeros_like(scores).scatter(1, scores.argsort(dim=1, descending=True),
                                          profile.sort(dim=1, descending=True).values)


def local(u, v, prior, delta, raw, words):
    size = delta.norm(dim=2)
    mass = unit(size)[:, :, None]
    amount = size.sum(1, keepdim=True)[:, :, None]
    direction = F.normalize(raw, dim=2)
    centered = direction - (mass * direction).sum(1, keepdim=True)
    logits = 100 * ((u[:, None, :] + amount * centered) @ words.T)
    patch = logits.softmax(2)
    shift = 100 * ((v - u) @ words.T)
    weight = (shift - shift.max(1, keepdim=True).values).exp()
    before = (mass * patch).sum(1)
    original = unit((before * weight * prior).sqrt())
    control = (.5 * (before.clamp_min(1e-35).log() + shift + prior.clamp_min(1e-35).log())).softmax(1)
    posterior = (logits + shift[:, None, :]).softmax(2)
    mean = (mass * posterior).sum(1)
    global_after = unit((mean * prior).sqrt())
    local_after = unit((mass * posterior.sqrt()).sum(1) * prior.sqrt())
    local_before = unit((mass * patch.sqrt()).sum(1) * (weight * prior).sqrt())
    voters = unit((posterior * prior[:, None, :]).sqrt())
    normalized = unit((mass * voters).sum(1))
    # The common multiplicative penalty is a word-specific affinity of the
    # patch distribution given the word to the original mass distribution.
    support = (mass * posterior.sqrt()).sum(1) / mean.clamp_min(1e-35).sqrt()
    penalty = unit(global_after * support)
    direct = ((mass * posterior) / mean[:, None, :].clamp_min(1e-35)).sqrt()
    explicit = (mass.sqrt() * direct).sum(1)
    error = torch.stack([(control - original).abs().max(), (support - explicit).abs().max(),
                         (penalty - local_after).abs().max(), (support.max() - 1.).clamp_min(0)]).max()
    wrong = unit(global_after * support.roll(301, 1))
    return {"replay": control, "move_inside": global_after, "agree_first": local_after,
            "agree_first_before": local_before, "normalize_first": normalized,
            "condition_order": restore_order(local_after, global_after),
            "condition_profile": restore_order(global_after, local_after),
            "wrong_support": wrong}, error
