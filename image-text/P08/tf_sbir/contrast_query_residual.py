"""Equal-angle controls for the sketch normalization direction at the final CLS read."""

import torch
from torch.nn import functional as F

from tf_sbir.sketch_contrast_transport import axis, static_patch_read

PATHS = ("static", "conditional", "constrained", "patch_pc", "spatial_flip", "spatial_null",
         "row_flip", "row_null", "orthogonal")


def factor(source, reference, substitute):
    """Reflect or exchange residuals while holding the signed reference component fixed."""
    ref = F.normalize(reference, dim=-1)
    def parallel(v):
        return (v*ref).sum(-1, keepdim=True)*ref
    part = parallel(source)
    residual = source-part
    swap = F.normalize(substitute-parallel(substitute), dim=-1)
    flip = part-residual
    null = part+swap*residual.norm(dim=-1, keepdim=True)
    # An exactly collinear substitute carries no alternative orientation.
    null = torch.where((swap.norm(dim=-1, keepdim=True)<.999), flip, null)
    scale = source.norm(dim=-1).clamp_min(1.)
    errors = [((v.norm(dim=-1)-source.norm(dim=-1))/scale).abs().max() for v in (flip, null)]
    errors += [((parallel(v)-part).norm(dim=-1)/scale).max() for v in (flip, null)]
    return flip, null, residual, torch.stack(errors).max()


def routes(keys, q_weight, q_bias, patches, initial, current, u, order):
    keys, q_weight, q_bias = keys.double(), q_weight.double(), q_bias.double()
    initial, current, u = initial.double(), current.double(), u.double()
    u = F.normalize(u-u.mean(1, keepdim=True), dim=1)
    shift = initial-current
    n, h, p, r = keys.shape
    a = patches.double()
    a = a-a.mean(1, keepdim=True)
    b = keys-keys.mean(2, keepdim=True)
    pc = torch.linalg.eigh(a @ a.transpose(-1, -2)).eigenvectors[..., -1]
    pc = F.normalize(pc-pc.mean(-1, keepdim=True), dim=-1)
    def rows(spatial):
        return torch.einsum("nhr,hrd->nhd", torch.einsum("np,nhpr->nhr", spatial, b), q_weight)
    spatial_flip, spatial_null, _, err_s = factor(u, pc, u[:, order])
    cue, leading = rows(u), rows(pc)
    row_flip, row_null, rest, err_r = factor(cue, leading, rows(u[:, order]))
    operators = torch.stack((cue, leading, rows(spatial_flip), rows(spatial_null), row_flip, row_null, rest))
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
    actual = cue
    a0 = F.normalize(actual, dim=-1)
    alignment = (a0*F.normalize(operators, dim=-1)).sum(-1).square().mean(-1)
    cosines = F.cosine_similarity(corrections, corrections[0], dim=-1)
    stats = torch.stack((rel, explained, alignment, cosines, torch.linalg.matrix_rank(operators).double()), dim=-1)
    err = torch.stack(((operators @ (shift-corrections).unsqueeze(-1)).abs().max(),
                       ((corrections*(shift-corrections)).sum(2)).abs().max(),
                       err_s, err_r))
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
