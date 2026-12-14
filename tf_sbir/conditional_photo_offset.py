"""Remove the shared photo preference within a word while retaining its mean visual score."""

import torch


def centroids(lexical, visual):
    """Fixed unlabeled reference photos only. Rows (including duplicates) have equal prior."""
    if lexical.ndim != 2 or visual.ndim != 2 or len(lexical) != len(visual):
        raise ValueError("Reference tables must correspond row for row")
    x = lexical.double()
    mass = x.sum(dim=0)
    if (mass <= 0).any() or (x < 0).any() or not torch.isfinite(x).all():
        raise ValueError("Every word must have positive support")
    weights = x/mass
    return (weights.T @ visual.double()).to(visual.dtype), 1/weights.square().sum(0)


def offsets(lexical, visual, means, preserve_mean=True):
    """For each noun w, correct only mu_w · (v_photo - mu_w) before word aggregation."""
    bias = visual @ means.T
    if preserve_mean:
        bias = bias-means.square().sum(1)
    return lexical*bias


def adjust(score, sketch_words, photo_offset, likelihood):
    return score-(sketch_words @ photo_offset.T)*(.5*likelihood)
