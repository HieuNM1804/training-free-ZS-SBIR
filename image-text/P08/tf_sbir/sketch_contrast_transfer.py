"""Which part of the final CLS intervention acts on the initial contrast?"""

import torch
from torch.nn import functional as F

from tf_sbir.sketch_contrast_transport import axis, static_patch_read

PATHS = ("static", "conditional", "contrast", "residual", "permuted", "other")


def exchange(native, fixed, u, order):
    """Swap spatial components in log-probability, then restore the probability simplex."""
    diff = fixed-native
    diff = diff-diff.mean(-1, keepdim=True)
    d = u.permute(1, 2, 0)
    v = d[:, :, order]
    primary = (diff*d).sum(-1, keepdim=True)*d
    control = (diff*v).sum(-1, keepdim=True)*v
    mass = torch.stack([part.square().sum(-1)/diff.square().sum(-1).clamp_min(1e-30)
                        for part in (primary, control)], dim=-1)
    y = torch.stack((fixed, native, native+primary, fixed-primary, native+control, fixed-control))
    return y, mass


def extract(reader, pixels, filters):
    v = reader.visual
    raw = v.conv1(pixels).flatten(2).transpose(1, 2)
    raw = torch.cat((v.class_embedding.expand(len(pixels), 1, -1), raw), dim=1)+v.positional_embedding
    u = axis(raw[:, 1:], v.ln_pre.eps)
    order = torch.randperm(len(u), generator=torch.Generator().manual_seed(42)).to(u.device)
    x = v.ln_pre(raw).transpose(0, 1)
    for layer in reader.blocks[:-1]:
        x = layer(x)
    last = reader.blocks[-1]
    z = last.ln_1(x[1:]).transpose(0, 1)
    att = last.attn
    q, k, _ = att.in_proj_weight.chunk(3)
    b = att.in_proj_bias.chunk(3)[0]
    n, sites, width = z.shape
    h, r = att.num_heads, width//att.num_heads
    query = F.linear(last.ln_1(x[0]), q, b).reshape(n, h, 1, r)
    keys = F.linear(z, k).reshape(n, sites, h, r).transpose(1, 2)
    native = (query @ keys.transpose(-1, -2)).squeeze(-2)*(r**-.5)
    fixed = F.linear(z, filters).transpose(1, 2)
    values, mass = exchange(native, fixed, u, order)
    a, b, c, d, e, f = values
    weights = values.softmax(-1)
    err = torch.stack(((a+b-c-d).abs().max(), (a+b-e-f).abs().max(), (weights.sum(-1)-1).abs().max()))
    return static_patch_read.pool(reader, z, weights), mass, err
