"""Factor common query effects into constant spatial logits and interactions with each image's keys."""

from itertools import product

import torch
from torch.nn import functional as F

from tf_sbir import static_patch_read


PATHS = tuple("".join(bits) for bits in product("01", repeat=4))


def factor(keys, kref, qcur, qinit, avg):
    keys = keys.double()-keys.double().mean(2, keepdim=True)
    kref = kref.double()-kref.double().mean(1, keepdim=True)
    def logits(k, v):
        return (k @ v.double().unsqueeze(-1)).squeeze(-1)/(keys.shape[-1]**.5)
    current = logits(keys, qcur)
    fixed = logits(keys, qinit)
    own = qinit.double()-qcur.double()-avg.double()
    common_map = logits(kref, avg).expand_as(current)
    key_interaction = logits(keys-kref, avg)
    query_interaction = logits(kref, own)
    own_interaction = logits(keys-kref, own)
    parts = torch.stack((common_map, key_interaction, query_interaction, own_interaction))
    flags = keys.new_tensor([[int(i) for i in name] for name in PATHS])
    scores = current+torch.einsum("ij,jnhp->inhp", flags, parts)
    error = torch.stack(((scores[-1]-fixed).abs().max(), (scores[0]-current).abs().max(),
                         (scores[12]-current-logits(keys, avg)).abs().max(),
                         (scores[3]-current-logits(keys, own)).abs().max()))
    scale = (fixed-current).square().sum((1, 2)).clamp_min(1e-30)
    gram = torch.einsum("inhp,jnhp->nij", parts, parts)/scale[:, None, None]
    return scores.softmax(-1).float(), gram, error


def extract(reader, pixels, bank, avg, kref):
    v, layer = reader.visual, reader.blocks[-1]
    raw = v.conv1(pixels).flatten(2).transpose(1, 2)
    raw = torch.cat((v.class_embedding.expand(len(pixels), 1, -1), raw), dim=1)+v.positional_embedding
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
    weights, details, e = factor(keys, kref, project(cur), project(init), avg)
    expected = F.linear(z, bank).transpose(1, 2).softmax(-1)
    e = torch.cat((e, (expected-weights[-1]).abs().max()[None]))
    return static_patch_read.pool(reader, z, weights), details, e
