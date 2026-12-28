"""Directional controls using independent, fixed unlabeled seen photo query displacements."""

import torch
from torch.nn import functional as F

COLS = ("actual", "reference", "mean", "remainder", "initial", "current", "centered_reference",
        "percentile", "cosine", "relative_norm")


def share(logits, u):
    z = logits.square().sum(2).clamp_min(1e-30)
    return (logits*u[:, None, :, None]).sum(2).square()/z


def fraction(keys, u, initial, current, bank, chunk=1024):
    """Args in head coordinates. Return only scalar diagnostics, never individual bank matches."""
    keys = keys-keys.mean(2, keepdim=True)
    u = F.normalize(u-u.mean(1, keepdim=True), dim=1)
    mu = bank.mean(0)
    movement = initial-current
    stack = torch.stack((movement, mu.expand_as(current), movement-mu, initial.expand_as(current), current), -1)
    # One fraction per head, followed by a mean over heads. Contrast is invariant to sign.
    observed, mean, residual, start, end = share(keys @ stack, u).mean(1).unbind(-1)
    total, centered, rank = [torch.zeros_like(observed, dtype=torch.double) for _ in range(3)]
    basis = (keys @ mu.unsqueeze(-1))
    for part in bank.split(chunk):
        responses = keys @ part.permute(1, 2, 0)
        fractions = share(responses, u).mean(1)
        total += fractions.double().sum(1)
        centered += share(responses-basis, u).mean(1).double().sum(1)
        rank += ((fractions < observed[:, None]).double()+.5*(fractions == observed[:, None])).sum(1)
    cosine = F.cosine_similarity(movement.flatten(1), mu.reshape(1, -1), dim=1)
    ratio = (movement-mu).flatten(1).norm(dim=1)/movement.flatten(1).norm(dim=1).clamp_min(1e-30)
    return torch.stack((observed, total/len(bank), mean, residual, start, end,
                        centered/len(bank), rank/len(bank), cosine, ratio), dim=1)


def components(reader, pixels):
    """LayerNorm beta cancels from each difference. Remove it also from the two endpoint tests."""
    from tf_sbir.sketch_contrast_transport import axis
    v, last = reader.visual, reader.blocks[-1]
    raw = v.conv1(pixels).flatten(2).transpose(1, 2)
    raw = torch.cat((v.class_embedding.expand(len(pixels), 1, -1), raw), dim=1)+v.positional_embedding
    u = axis(raw[:, 1:], v.ln_pre.eps).squeeze(-1).T
    x = v.ln_pre(raw).transpose(0, 1)
    initial = last.ln_1(x[0])-last.ln_1.bias
    for layer in reader.blocks[:-1]:
        x = layer(x)
    current = last.ln_1(x[0])-last.ln_1.bias
    z = last.ln_1(x[1:]).transpose(0, 1)
    n, sites, width = z.shape
    h = last.attn.num_heads
    q, k, _ = last.attn.in_proj_weight.chunk(3)
    keys = F.linear(z, k).reshape(n, sites, h, width//h).transpose(1, 2)
    def projected(t):
        return F.linear(t, q).reshape(n, h, width//h)
    return keys, u, projected(initial), projected(current)
