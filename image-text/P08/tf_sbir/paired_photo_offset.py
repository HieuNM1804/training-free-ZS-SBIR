"""Estimate each lexical photo offset from two distinct draws of reference row IDs."""

import torch


def parameters(words, values):
    w = words.double()
    x = values.double()
    w = w/w.sum(0)
    support = 1-w.square().sum(0)
    if not torch.isfinite(support).all() or (support <= 0).any():
        raise ValueError("A word needs at least two supported rows for paired estimation")
    mu = w.T @ x
    slope = ((w*(1-w)).T @ x)/support[:, None]
    self_score = w.square().T @ x.square().sum(1)
    intercept = (mu.square().sum(1)-self_score)/support
    return slope.to(values), intercept.to(values)


def offset(words, values, params):
    slope, intercept = params
    return (values @ slope.T-intercept)*words
