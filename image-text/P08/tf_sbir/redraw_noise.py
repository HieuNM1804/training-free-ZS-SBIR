"""Condition two independently computed descriptors on patch-level covariance from one sketch."""

import torch


def patch_factors(parts, exact_directions, mass, total, native_whitener, patch_whitener, scale):
    # Each branch is the sum of 49 contributions. Center both conditional locations
    # around their actual image-level mean before comparing directions between branches.
    u = exact_directions * total[:, None, None]
    u = u - (mass[:, :, None] * u).sum(1, keepdim=True)
    v = parts / mass.clamp_min(1e-16)[:, :, None] - parts.sum(1, keepdim=True)
    if scale == "location":
        weight = mass.sqrt()
    elif scale == "mean":
        weight = mass / (1 - mass.square().sum(1, keepdim=True)).clamp_min(1e-8).sqrt()
    else:
        raise ValueError(scale)
    return (weight[:, :, None] * u) @ native_whitener, (weight[:, :, None] * v) @ patch_whitener


def system(h, other=None):
    gram = h @ h.transpose(1, 2)
    if other is not None:
        gram = gram + other @ other.transpose(1, 2)
    # The T4 build lacks the CUDA batched Cholesky solve. Only these small
    # 49-by-49 systems and their right hand sides go through host LAPACK.
    eye = torch.eye(gram.shape[1], dtype=torch.float64)
    return torch.linalg.cholesky(gram.cpu().double() + eye)


def solve(cholesky, vector):
    return torch.cholesky_solve(vector.cpu().double(), cholesky).to(vector)


def condition(native, visual, hu, hv, mode):
    """Whitened posterior mean for a unit-variance prior via a 49-dimensional linear solve."""
    xu, xv = native[:, :, None], visual[:, :, None]
    if mode == "separate":
        cu = solve(system(hu), hu @ xu)
        cv = solve(system(hv), hv @ xv)
    else:
        if mode == "flipped":
            hv = -hv
        elif mode == "shuffled":
            hv = hv.roll(17, 1)
        elif mode != "shared":
            raise ValueError(mode)
        cu = solve(system(hu, hv), hu @ xu + hv @ xv)
        cv = cu
    return (xu - hu.transpose(1, 2) @ cu)[:, :, 0], (xv - hv.transpose(1, 2) @ cv)[:, :, 0]


def cross_sign_gain(du, dv, hu, hv):
    """Log density under the observed cross-block sign minus that under the opposite sign.

    Both models have exactly the same determinant and both marginal covariances.
    Multiple real redraws can be evaluated as columns of du and dv.
    """
    factor = system(hu, hv)
    a = hu @ du
    b = hv @ dv
    return 2 * (a * solve(factor, b)).sum(1)


def lexical(native, directions, mass, variation, words):
    raw = (100 * (native @ words.T)).softmax(1)
    mean = (mass[:, :, None] * directions).sum(1)
    local = native[:, None, :] + variation[:, None, None] * (directions - mean[:, None, :])
    p = (mass[:, :, None] * (100 * (local @ words.T)).softmax(2)).sum(1)
    return {"raw": raw, "value": p}
