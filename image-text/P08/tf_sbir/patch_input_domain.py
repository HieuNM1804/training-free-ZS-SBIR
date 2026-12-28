"""Separate the contributions of spatially constant filters, detail, position and biases to CLS attention."""

import torch
from torch.nn import functional as F


COMPONENTS = ("constant", "detail", "position", "bias")
METRICS = ("patch_mass", "log_odds", "entropy_cost", "log_prior", "self_logit",
           *("mean_"+k for k in COMPONENTS), *("select_"+k for k in COMPONENTS),
           *("spread_"+k for k in COMPONENTS), "total_spread",
           *("value_"+k for k in COMPONENTS), "cls_value")
SENSORY = ("constant_norm", "detail_norm", "position_norm", "patch_norm", "constant_to_detail",
           "patch_content_spread", "detail_share", "constant_share", "position_share")


def center(t):
    return t-t.mean(-1, keepdim=True)


def split_filters(v, pixels):
    """Split the learned filters, leaving the image untouched. Preserve all three input channels."""
    w = v.conv1.weight
    full = v.conv1(pixels).flatten(2).transpose(1, 2)
    dc_w = w.mean((2, 3), keepdim=True).expand_as(w).contiguous()
    dc = F.conv2d(pixels, dc_w, stride=v.conv1.stride).flatten(2).transpose(1, 2)
    return dc, full-dc, v.positional_embedding[1:].expand_as(full), full


def trace(v, pixels):
    dc, detail, position, full = split_filters(v, pixels)
    block = v.transformer.resblocks[0]
    n1, n2 = v.ln_pre, block.ln_1
    inputs = full + position
    x = n1(inputs)
    z = n2(x)
    a = center(inputs).square().mean(2, keepdim=True).add(n1.eps).rsqrt()
    b = center(x).square().mean(2, keepdim=True).add(n2.eps).rsqrt()
    pieces = [center(center(piece)*a*n1.weight)*b*n2.weight for piece in (dc, detail, position)]
    pieces.append(center(n1.bias)*b*n2.weight+n2.bias)
    state = n1(v.class_embedding+v.positional_embedding[0]).view(1, 1, -1).expand(len(z), 1, -1)
    cls = n2(state)
    attn = block.attn
    h, d = attn.num_heads, attn.embed_dim//attn.num_heads
    wq, wk, wv = attn.in_proj_weight.chunk(3)
    bq, bk, bv = attn.in_proj_bias.chunk(3)

    def split(t):
        return t.reshape(*t.shape[:2], h, d).transpose(1, 2)

    query = split(F.linear(cls, wq, bq)) / d**.5
    dot = lambda t: (query@split(t).transpose(2, 3)).squeeze(2)
    all_tokens = torch.cat((cls, z), dim=1)
    # The key bias contributes an identical offset to every logit and cancels.
    scores = dot(F.linear(all_tokens, wk))
    alpha = scores.softmax(2)
    log_conditional = scores[:, :, 1:].log_softmax(2)
    prob = log_conditional.exp()
    components = torch.stack([dot(F.linear(t, wk)) for t in pieces], 3)
    values = [split(F.linear(t, wv)) for t in pieces]
    actual = split(F.linear(all_tokens, wv, bv))
    attn_out = (alpha.unsqueeze(2)@actual).squeeze(2).flatten(1)
    readout = state[:, 0] + attn.out_proj(attn_out)
    check_input = torch.cat((state, x), dim=1).transpose(0, 1)
    deployed = (check_input+block.attention(n2(check_input)))[0]
    errors = torch.stack([(sum(pieces)-z).abs().max(), (scores[:, :, 1:]-components.sum(3)).abs().max(),
                          (readout-deployed).abs().max(), (sum(values)+bv.reshape(h, 1, d)-actual[:, :, 1:]).abs().max()])
    bias = scores[:, :, 0]
    prior = torch.full_like(bias, float(torch.log(torch.tensor(z.size(1), dtype=torch.double))))
    entropy = (prob * (log_conditional+prior[:, :, None])).sum(2)
    per_patch = (prob[..., None]*components).sum(2)
    mean = components.mean(2)
    select = per_patch-mean
    logits = scores[:, :, 1:].logsumexp(2) - bias
    moment_error = (prior - bias + (mean+select).sum(2) - entropy - logits).abs().max()
    own = split(F.linear(cls, wv))[:, :, 0]
    norms = torch.stack([(alpha[:, :, None, 1:]@t).squeeze(2).norm(dim=2) for t in values], 2)
    stats = torch.cat([(1-alpha[:, :, 0])[:, :, None], logits[..., None], entropy[..., None],
                       prior[..., None], bias[..., None], mean, select, components.std(2, unbiased=False),
                       scores[:, :, 1:].std(2, unbiased=False)[..., None], norms,
                       (alpha[:, :, :1]*own).norm(dim=2, keepdim=True)], dim=2)
    c, u, p, y = [center(t) for t in (dc, detail, position, inputs)]
    total = y.square().sum(2).clamp_min(1e-15)
    raw = torch.stack([c.norm(dim=2), u.norm(dim=2), p.norm(dim=2), y.norm(dim=2),
            F.cosine_similarity(c, u, dim=2), (full-full.mean(1, keepdim=True)).norm(dim=2),
            (u*y).sum(2)/total, (c*y).sum(2)/total, (p*y).sum(2)/total], 2)
    assert stats.shape[2] == len(METRICS) and raw.shape[2] == len(SENSORY)
    return stats, raw.mean(1), torch.cat((errors, moment_error[None])), (state, x, scores, components, values, actual)
