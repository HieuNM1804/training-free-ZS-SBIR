"""How much spatial variation follows a single initial normalization direction?"""

import torch
from torch.nn import functional as F

from tf_sbir.sketch_contrast_transport import axis

KEYS = ("input", "attention", "isolated", "after_attention", "mlp", "output", "permutation")


def fraction(x, u):
    y = x-x.mean(0, keepdim=True)
    component = (u*y).sum(0)
    return component.square().sum(1)/y.square().sum((0, 2)).clamp_min(1e-30)


def measure(reader, pixels, depth=8):
    v = reader.visual
    raw = v.conv1(pixels).flatten(2).transpose(1, 2)
    raw = torch.cat((v.class_embedding.expand(len(pixels), 1, -1), raw), dim=1)+v.positional_embedding
    u = axis(raw[:, 1:], v.ln_pre.eps)
    order = torch.randperm(len(u), generator=torch.Generator().manual_seed(42)).to(u.device)
    x = v.ln_pre(raw).transpose(0, 1)
    results = []
    for layer in reader.blocks[:depth]:
        n = layer.ln_1(x)
        a = layer.attention(n)
        att = layer.attn
        own = att.out_proj(F.linear(n[1:], att.in_proj_weight.chunk(3)[2], att.in_proj_bias.chunk(3)[2]))
        z = x+a
        f = layer.mlp(layer.ln_2(z))
        y = z+f
        entries = [fraction(r, u) for r in (x[1:], a[1:], own, z[1:], f[1:], y[1:])]
        entries.append(fraction(a[1:], u[order]))
        results.append(torch.stack(entries, dim=1))
        x = y
    return torch.stack(results, dim=1)
