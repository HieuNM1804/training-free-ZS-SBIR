"""Decompose per-token shares into aggregate energy, allocation and interference."""

import torch

from tf_sbir.patch_input_domain import split_filters, center


NAMES = ("patch_share", "pooled_share", "allocation", "covariance_check", "no_interference",
         "interference", "constant_rms", "detail_rms", "position_rms", "constant_sites", "detail_sites",
         "detail_gain", "constant_gain", "mean_total_square", "unit_gain_share", "post_gain_share")


def moments(dc, detail, position, ln):
    pieces = [center(t.double()) for t in (dc, detail, position)]
    c, u, p = pieces
    norm2 = lambda v: v.square().sum(2)
    scale = c.shape[2]*ln.eps
    y = c + u + p
    e = norm2(y)
    numerator = (c*y).sum(2)
    shares = numerator / e
    mean = lambda v: v.mean(1)
    pooled = mean(numerator) / mean(e)
    patch = mean(shares)
    cov = mean((e-mean(e)[:, None])*(shares-patch[:, None]))
    check = -cov/mean(e)
    assert (check-(patch-pooled)).abs().max() < 1e-9
    simple = mean(norm2(c))/sum(mean(norm2(t)) for t in pieces)
    sites = lambda v: norm2(v).sum(1).square()/norm2(v).square().sum(1).clamp_min(1e-30)
    rms = lambda v: mean(norm2(v)).sqrt()
    # Ratio of detail or constant energy after a per-token denominator vs a pooled denominator.
    gain = lambda v: mean(norm2(v)/(e+scale)) / (mean(norm2(v))/(mean(e)+scale)).clamp_min(1e-30)
    unit_gain = mean(numerator/(e+scale)) / mean(e/(e+scale))
    gain2 = ln.weight.double().square()
    affine = mean((c*y*gain2).sum(2)/(e+scale)) / mean((y.square()*gain2).sum(2)/(e+scale))
    return torch.stack([patch, pooled, patch-pooled, check, simple, pooled-simple, rms(c), rms(u),
                        rms(p), sites(c), sites(u), gain(u), gain(c), mean(e), unit_gain, affine], 1)


def measure(v, pixels):
    dc, detail, position, _ = split_filters(v, pixels)
    out = moments(dc, detail, position, v.ln_pre)
    assert torch.isfinite(out).all()
    return out
