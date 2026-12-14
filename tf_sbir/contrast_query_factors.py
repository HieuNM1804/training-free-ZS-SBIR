"""Factor the change of centered patch logits by reference origin and spatial direction."""

from itertools import product

import torch
from torch.nn import functional as F

from tf_sbir.sketch_contrast_transport import axis, static_patch_read

PATHS = tuple("".join(bits) for bits in product("01", repeat=4))


def factor(keys, u, qcur, qinit, avg):
    keys = keys.double()-keys.double().mean(2, keepdim=True)
    u = u.double()-u.double().mean(1, keepdim=True)
    u = F.normalize(u, dim=1)[:, None, :]
    def logits(v):
        return (keys @ v.double().unsqueeze(-1)).squeeze(-1)/(keys.shape[-1]**.5)
    current, fixed, common = map(logits, (qcur, qinit, avg))
    residual = fixed-current-common
    def divide(z):
        projection = u*(z*u).sum(-1, keepdim=True)
        return projection, z-projection
    parts = torch.stack((*divide(common), *divide(residual)))
    flags = keys.new_tensor([[int(i) for i in name] for name in PATHS])
    scores = current+torch.einsum("ij,jnhp->inhp", flags, parts)
    error = torch.stack(((scores[-1]-fixed).abs().max(), (scores[0]-current).abs().max(),
                         (parts[::2]*parts[1::2]).sum(-1).abs().max(),
                         (scores[10]-current-divide(fixed-current)[0]).abs().max()))
    scale = (fixed-current).square().sum((1, 2)).clamp_min(1e-30)
    power = parts.square().sum((2, 3)).T/scale[:, None]
    cross = 2*(parts[:2]*parts[2:]).sum((2, 3)).T/scale[:, None]
    return scores.softmax(-1).float(), torch.cat((power, cross), 1), error


def extract(reader, pixels, bank, avg):
    v, layer = reader.visual, reader.blocks[-1]
    raw = v.conv1(pixels).flatten(2).transpose(1, 2)
    raw = torch.cat((v.class_embedding.expand(len(pixels), 1, -1), raw), dim=1)+v.positional_embedding
    u = axis(raw[:, 1:], v.ln_pre.eps).squeeze(-1).T
    x = v.ln_pre(raw).transpose(0, 1)
    init = layer.ln_1(x[0])
    for block in reader.blocks[:-1]:
        x = block(x)
    cur = layer.ln_1(x[0])
    z = layer.ln_1(x[1:]).transpose(0, 1)
    n, p, width = z.shape
    h = layer.attn.num_heads
    q, k, _ = layer.attn.in_proj_weight.chunk(3)
    bq = layer.attn.in_proj_bias.chunk(3)[0]
    keys = F.linear(z, k).reshape(n, p, h, width//h).transpose(1, 2)
    def project(y):
        return F.linear(y, q, bq).reshape(n, h, width//h)
    weights, details, e = factor(keys, u, project(cur), project(init), avg)
    expected = F.linear(z, bank).transpose(1, 2).softmax(-1)
    e = torch.cat((e, (expected-weights[-1]).abs().max()[None]))
    return static_patch_read.pool(reader, z, weights), details, e
