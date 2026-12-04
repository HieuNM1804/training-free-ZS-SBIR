"""Evaluate visual similarities on the same text-score-matched relevance comparisons."""
import numpy as np
import torch
from torch.nn.functional import normalize


def matched_triplets(text_scores, relevant, included):
    positive = included[relevant[included]]
    negative = included[~relevant[included]]
    negative = negative[np.argsort(text_scores[negative], kind="stable")]
    scores = text_scores[negative]
    low = np.searchsorted(scores, text_scores[positive], side="left") - 1
    high = np.searchsorted(scores, text_scores[positive], side="right")
    valid = (low >= 0) & (high < len(negative))
    return positive[valid], negative[low[valid]], negative[high[valid]]


def contrast(scores, triplet):
    pos, low, high = triplet
    text_pos, text_low, text_high = scores[0, pos], scores[0, low], scores[0, high]
    fraction = (text_pos - text_low) / (text_high - text_low)
    assert np.all((fraction > 0) & (fraction < 1))
    lower = scores[:, pos] - scores[:, low]
    upper = scores[:, pos] - scores[:, high]
    wins = ((np.sign(lower) + np.sign(upper)) / 4 + .5).mean(axis=1)
    margins = (lower * (1 - fraction) + upper * fraction).mean(axis=1)
    assert wins[0] == .5 and abs(margins[0]) < 1e-12
    return wins, margins


def matched_null(u, basis, permutation, signs):
    """Rotate the lexical plane while preserving its rank and its angle to u."""
    rotated_u = u[:, permutation] * signs
    rotation_axis = normalize(rotated_u - u, dim=1)
    rotated_basis = basis[:, permutation] * signs[None, :, None]
    null_basis = rotated_basis - 2 * rotation_axis[:, :, None] * (
        rotation_axis[:, None, :] @ rotated_basis
    )
    return null_basis


def orthogonal_cosine(gallery, basis, residual):
    squared = (gallery @ basis).square().sum(dim=1)
    gallery_norm = (1 - squared).clamp_min(0).sqrt()
    assert gallery_norm.min() > 1e-8 and residual.norm() > 1e-8
    return (gallery @ (residual / residual.norm())) / gallery_norm
