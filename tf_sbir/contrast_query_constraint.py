"""State-space correction for a single initial contrast in each final attention head."""

import torch
from torch.nn import functional as F

from tf_sbir.sketch_contrast_transport import axis, static_patch_read

PATHS = ("static", "conditional", "constrained", "remainder", "permuted", "same_length", "logits")


def correct(keys, q_weight, shift, u):
    """Smallest change achieving the desired spatial log-odds contrast in every head.

    keys [N,H,P,R], q_weight [H,R,D], u [N,P]. The key bias cancels
    because u is centered on the spatial dimension. No gallery is read.
    """
    response = torch.einsum("np,nhpr->nhr", u, keys)
    operator = torch.einsum("nhr,hrd->nhd", response, q_weight)
    # SVD of the short matrix avoids squaring the condition number.
    row_projection = torch.linalg.pinv(operator) @ (operator @ shift.unsqueeze(-1))
    return row_projection.squeeze(-1), operator


def routes(keys, q_weight, q_bias, initial, current, u, order):
    keys, q_weight, q_bias = keys.double(), q_weight.double(), q_bias.double()
    initial, current, u = initial.double(), current.double(), u.double()
    u = F.normalize(u-u.mean(1, keepdim=True), dim=1)
    shift = initial-current
    move, operator = correct(keys, q_weight, shift, u)
    fake, _ = correct(keys, q_weight, shift, u[:, order])
    remaining = shift-move
    size = move.norm(dim=1, keepdim=True)
    placebo = size*F.normalize(remaining, dim=1)
    states = torch.stack((initial, current, current+move, current+remaining, current+fake, current+placebo))
    query = torch.einsum("snd,hrd->snhr", states, q_weight)+q_bias
    logits = torch.einsum("snhr,nhpr->snhp", query, keys)*(keys.shape[3]**-.5)
    start, end, replacement = logits[:3]
    def spatial(x):
        return (x*u[:, None, :]).sum(-1, keepdim=True)
    swapped = end+u[:, None, :]*spatial(start-end)
    logits = torch.cat((logits, swapped[None]))
    p = logits.log_softmax(-1)
    def norm(x):
        return x.norm(dim=-1)
    def dist(x):
        return (x-x.mean(-1, keepdim=True)).square().sum((1, 2))
    denom = dist(start-end).clamp_min(1e-30)
    det = torch.stack((norm(move), norm(remaining), norm(shift), norm(fake), norm(placebo),
                       dist(replacement-end)/denom, dist(replacement-swapped)/denom, dist(swapped-end)/denom,
                       torch.linalg.matrix_rank(operator).double()), dim=1)
    err = torch.stack(((spatial(p[2])-spatial(p[0])).abs().max(),
                       (spatial(p[3])-spatial(p[1])).abs().max(),
                       (spatial(p[5])-spatial(p[1])).abs().max(),
                       (spatial(p[6])-spatial(p[0])).abs().max(),
                       ((move*remaining).sum(1)).abs().max(),
                       (det[:, 5]-det[:, 6]-det[:, 7]).abs().max()))
    return logits.softmax(-1).float(), det, err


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
    weights, det, err = routes(keys, q.reshape(h, r, width), b.reshape(h, r), initial, current, u, order)
    folded = F.linear(z, filters).transpose(1, 2).softmax(-1)
    err = torch.cat((err, (folded-weights[0]).abs().max().reshape(1)))
    return static_patch_read.pool(reader, z, weights), det, err
