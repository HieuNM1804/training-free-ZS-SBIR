"""Represent one image by the covariance of two frozen visual readouts at its patch locations."""

import torch
from torch.nn import functional as F


def axes(x, count=64):
    x = x.double().cpu()
    mean = x.mean(0)
    centered = x - mean
    values, vec = torch.linalg.eigh(centered.T @ centered / len(x))
    selected = torch.arange(len(values) - 1, len(values) - count - 1, -1)
    basis = vec[:, selected] / (values[selected].clamp_min(0) + values.mean()).sqrt()
    return mean.float().cuda(), basis.float().cuda()


def describe(native, patch, parts, exact, mass, variation, native_axes, patch_axes):
    mu, wu = native_axes
    mv, wv = patch_axes
    mean_u = (native - mu) @ wu
    mean_v = (patch - mv) @ wv
    u = (exact * variation[:, None, None]) @ wu
    u = u - (mass[:, :, None] * u).sum(1, keepdim=True)
    v = (parts @ wv) / mass.clamp_min(1e-16)[:, :, None]
    v = v - (mass[:, :, None] * v).sum(1, keepdim=True)
    fields = {"mean_u": mean_u, "mean_v": mean_v}
    for scale, weight in (("location", mass.sqrt()), ("mean", mass / (1 - mass.square().sum(1, keepdim=True)).clamp_min(1e-8).sqrt())):
        x = weight[:, :, None] * u
        y = weight[:, :, None] * v
        fields[scale + "_cross"] = x.transpose(1, 2) @ y
        fields[scale + "_shuffled"] = x.transpose(1, 2) @ y.roll(17, 1)
        fields[scale + "_uu"] = x.transpose(1, 2) @ x
        fields[scale + "_vv"] = y.transpose(1, 2) @ y
    return fields


def inverse_root(mat):
    device = mat.device
    # Small matrices. CPU LAPACK supports both Kaggle T4s and reproduces the solve.
    val, vec = torch.linalg.eigh(mat.double().cpu())
    return ((vec * (1 + val.clamp_min(0)).rsqrt()[:, None, :]) @ vec.transpose(1, 2)).float().to(device)


def descriptors(fields, d, scale):
    u = fields["mean_u"][:, :d].float()
    v = fields["mean_v"][:, :d].float()
    first = u[:, :, None] * v[:, None, :]
    cross, shuffled, cu, cv = (fields[scale + "_" + k][:, :d, :d].float() for k in ("cross", "shuffled", "uu", "vv"))
    iu = inverse_root(cu)
    iv = inverse_root(cv)
    matrices = {"first": first, "cross": cross, "moment": first + cross, "correlation": iu @ cross @ iv,
                "shuffled_cross": shuffled, "shuffled_moment": first + shuffled, "shuffled_correlation": iu @ shuffled @ iv,
                "uu": cu, "vv": cv}
    return {k: F.normalize(m.flatten(1), dim=1) for k, m in matrices.items()}
