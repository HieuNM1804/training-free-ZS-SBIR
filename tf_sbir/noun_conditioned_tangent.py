"""Condition visual cosine on the identity of an agreeing public word."""

import torch
from torch.nn import functional as F


def axes(visual, probability):
    # These are reference moments. All rows have the same base measure.
    v = visual.double()
    p = probability.double()
    centered = v - v.mean(0)
    means = F.normalize(p.T @ centered)
    # The between-noun moment attributes leverage to words with concentrated
    # reference support. Report the effective number of supporting rows.
    effective_count = p.sum(0).square() / p.square().sum(0).clamp_min(1e-30)
    return means.to(visual), effective_count


def split_unit(x, frame):
    cos = x @ frame.T
    length = (1 - cos.square()).clamp_min(0).sqrt()
    return cos, length


def residual_pair(p, q, x, y, frame, normalize=True):
    # Pairwise masked sum of conditional image cosines without materializing
    # a [queries, photos, 601] tensor.
    a, la = split_unit(x, frame)
    b, lb = split_unit(y, frame)
    if normalize:
        p = p / la.clamp_min(1e-6)
        q = q / lb.clamp_min(1e-6)
    along = (p * a) @ (q * b).T
    return (p @ q.T) * (x @ y.T) - along


def transport_pair(p, q, x, y, frame):
    # Transport each observation along its shortest spherical geodesic
    # to the word's pole. The remaining tangent direction has magnitude
    # equal to the original angular distance, not the projected length.
    def coordinates(v):
        a, length = split_unit(v, frame)
        angle = torch.atan2(length, a)
        return a, angle / length.clamp_min(1e-6), angle
    a, w, alpha = coordinates(x)
    b, h, beta = coordinates(y)
    cross = ((p * w) @ (q * h).T) * (x @ y.T) - ((p * w * a) @ (q * h * b).T)
    squared = (p * alpha.square()) @ q.T + p @ (q * beta.square()).T - 2 * cross
    return squared


def explicit(p, q, x, y, frame):
    def values(z):
        projection = z @ frame.T
        residual = z[:, None, :] - projection[:, :, None] * frame[None]
        direction = F.normalize(residual, dim=2)
        return direction, direction * torch.acos(projection.clamp(-1, 1))[:, :, None]
    a, t = values(x)
    b, s = values(y)
    weights = p[:, None, :] * q[None, :, :]
    cosine = (a[:, None, :, :] * b[None, :, :, :]).sum(3)
    distance = (t[:, None, :, :] - s[None, :, :, :]).square().sum(3)
    return (cosine * weights).sum(2), (distance * weights).sum(2)
