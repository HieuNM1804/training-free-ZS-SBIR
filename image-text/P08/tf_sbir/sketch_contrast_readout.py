"""Separate carrying the contrast inside CLIP from directly reading it at the end."""

import torch
from torch.nn import functional as F

from tf_sbir.sketch_contrast_transport import axis, static_patch_read

PATHS = ("native", "mean", "only", "remove", "reflect", "permuted", "wrong_only")


def decompose(weights, u, order):
    """weights has [batch, heads, patches], u is [patches, batch, 1]."""
    basis = u.permute(1, 2, 0)
    wrong = basis[:, :, order]
    avg = weights.mean(2, keepdim=True).expand_as(weights)
    contrast = ((weights-avg)*basis).sum(-1, keepdim=True)*basis
    shuffled = ((weights-avg)*wrong).sum(-1, keepdim=True)*wrong
    return torch.stack((weights, avg, avg+contrast, weights-contrast, weights-2*contrast,
                        weights-shuffled, avg+shuffled))


def extract(reader, pixels, filters):
    v = reader.visual
    raw = v.conv1(pixels).flatten(2).transpose(1, 2)
    raw = torch.cat((v.class_embedding.expand(len(pixels), 1, -1), raw), dim=1)+v.positional_embedding
    u = axis(raw[:, 1:], v.ln_pre.eps)
    order = torch.randperm(len(u), generator=torch.Generator().manual_seed(42)).to(u.device)
    x = v.ln_pre(raw).transpose(0, 1)
    for block in reader.blocks[:-1]:
        x = block(x)
    z = reader.blocks[-1].ln_1(x[1:]).transpose(0, 1)
    w = F.linear(z, filters).transpose(1, 2).softmax(-1)
    all_w = decompose(w, u, order)
    native, mean, only, removed, reflected, _, wrong = all_w
    def energy(d):
        return d.square().sum(-1)
    denom = energy(native-mean).clamp_min(1e-30)
    fractions = torch.stack([energy(only-mean)/denom, energy(wrong-mean)/denom], dim=-1)
    err = torch.stack(((all_w.sum(-1)-1).abs().max(),
                       (only+removed-mean-native).abs().max(),
                       (energy(native)-energy(reflected)).abs().max()))
    return static_patch_read.pool(reader, z, all_w), fractions, err
