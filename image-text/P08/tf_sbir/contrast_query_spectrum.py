"""Does the initial contrast matter beyond strong anisotropy of the last patch keys?"""

import torch
from torch.nn import functional as F

from tf_sbir.sketch_contrast_transport import axis, static_patch_read

PATHS = ("static", "conditional", "constrained", "permuted", "random", "patch_pc", "head_pc", "head_orthogonal")


def leading(gram):
    return torch.linalg.eigh(gram).eigenvectors[..., -1]


def routes(keys, q_weight, q_bias, patches, initial, current, u, order):
    keys, q_weight, q_bias = keys.double(), q_weight.double(), q_bias.double()
    initial, current, u = initial.double(), current.double(), u.double()
    u = F.normalize(u-u.mean(1, keepdim=True), dim=1)
    shift = initial-current
    n, h, p, r = keys.shape
    # Leading left singular directions of the spatially centered patch table
    # and of each head's map from normalized CLS to centered patch logits.
    a = patches.double()
    a = a-a.mean(1, keepdim=True)
    b = keys-keys.mean(2, keepdim=True)
    head = b @ (q_weight @ q_weight.transpose(-1, -2)) @ b.transpose(-1, -2)
    pc = leading(a @ a.transpose(-1, -2))
    y = leading(head)
    v = u[:, None, :].expand(n, h, p)
    orthogonal = F.normalize(y-(v*y).sum(-1, keepdim=True)*v, dim=2)
    def rows(spatial):
        return torch.einsum("nhr,hrd->nhd", torch.einsum("nhp,nhpr->nhr", spatial, b), q_weight)
    def repeat(x):
        return x[:, None].expand(n, h, p)
    random = torch.randn(h, current.shape[1], dtype=torch.double, generator=torch.Generator().manual_seed(42))
    operators = torch.stack((rows(v), rows(repeat(u[:, order])), random.to(u.device).expand(n, -1, -1),
                             rows(repeat(pc)), rows(y), rows(orthogonal)))
    # Vectorize all interventions using the same original queries and keys.
    corrections = (torch.linalg.pinv(operators) @ (operators @ shift.unsqueeze(-1))).squeeze(-1)
    states = torch.cat((initial[None], current[None], current[None]+corrections))
    query = torch.einsum("snd,hrd->snhr", states, q_weight)+q_bias
    logits = torch.einsum("snhr,nhpr->snhp", query, keys)*(r**-.5)
    centered = logits-logits.mean(-1, keepdim=True)
    full = centered[0]-centered[1]
    moves = centered[2:]-centered[1]
    base = full.square().sum((1, 2)).clamp_min(1e-30)
    rel = corrections.square().sum(-1)/shift.square().sum(-1).clamp_min(1e-30)
    explained = 1-(moves-full).square().sum((2, 3))/base
    actual = rows(v)
    a0 = F.normalize(actual, dim=-1)
    alignment = (a0*F.normalize(operators, dim=-1)).sum(-1).square().mean(-1)
    cosines = F.cosine_similarity(corrections, corrections[0], dim=-1)
    stats = torch.stack((rel, explained, alignment, cosines, torch.linalg.matrix_rank(operators).double()), dim=-1)
    err = torch.stack(((operators @ (shift-corrections).unsqueeze(-1)).abs().max(),
                       ((corrections*(shift-corrections)).sum(2)).abs().max(),
                       (orthogonal*v).sum(-1).abs().max()))
    return logits.softmax(-1).float(), stats.transpose(0, 1), err


def extract(reader, pixels, filters):
    v, last = reader.visual, reader.blocks[-1]
    raw = v.conv1(pixels).flatten(2).transpose(1, 2)
    raw = torch.cat((v.class_embedding.expand(len(pixels), 1, -1), raw), dim=1)+v.positional_embedding
    u = axis(raw[:, 1:], v.ln_pre.eps).squeeze(-1).T
    order = torch.randperm(u.shape[1], generator=torch.Generator().manual_seed(42)).to(u.device)
    x = v.ln_pre(raw).transpose(0, 1)
    initial = last.ln_1(x[0])
    for layer in reader.blocks[:-1]:
        x = layer(x)
    current = last.ln_1(x[0])
    z = last.ln_1(x[1:]).transpose(0, 1)
    att = last.attn
    h = att.num_heads
    n, sites, width = z.shape
    r = width//h
    q, k, _ = att.in_proj_weight.chunk(3)
    b = att.in_proj_bias.chunk(3)[0]
    keys = F.linear(z, k).reshape(n, sites, h, r).transpose(1, 2)
    weights, det, err = routes(keys, q.reshape(h, r, width), b.reshape(h, r), z, initial, current, u, order)
    folded = F.linear(z, filters).transpose(1, 2).softmax(-1)
    err = torch.cat((err, (folded-weights[0]).abs().max().reshape(1)))
    return static_patch_read.pool(reader, z, weights), det, err
