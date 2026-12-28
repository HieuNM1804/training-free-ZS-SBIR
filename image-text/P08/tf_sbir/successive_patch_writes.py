"""Independent CLS patch-message interventions in consecutive frozen attention blocks."""

import torch
from torch.nn import functional as F


MODES = ("silent", "uniform", "observed")


def messages(layer, cls, patches):
    """Keep projection biases, CLS value and all attention denominators intact at each input."""
    d, n, _ = patches.shape
    a = layer.attn
    h = a.num_heads
    c = cls.shape[1] // h
    x = layer.ln_1(torch.cat((cls[None], patches), 0)).transpose(0, 1)
    qw, kw, vw = a.in_proj_weight.chunk(3)
    qb, kb, vb = a.in_proj_bias.chunk(3)
    query = F.linear(x[:, :1], qw, qb).reshape(n, h, 1, c)
    key = F.linear(x, kw, kb).reshape(n, d+1, h, c).transpose(1, 2)
    val = F.linear(x, vw).reshape(n, d+1, h, c).transpose(1, 2)
    weight = ((query @ key.transpose(2, 3)) * (c**-.5)).softmax(3)
    self_value = (weight[..., :1] @ val[:, :, :1]).flatten(1)
    base = cls + a.out_proj(self_value + vb)
    p = weight[..., 1:]
    uniform = (p.sum(-1) * val[:, :, 1:].mean(2)).flatten(1)
    observed = (p @ val[:, :, 1:]).flatten(1)
    return torch.stack((base, base + F.linear(uniform, a.out_proj.weight),
                        base + F.linear(observed, a.out_proj.weight)))


def finish(layer, seq):
    return seq + layer.mlp(layer.ln_2(seq))


def grid(first, last, seq, read):
    # All patch outputs of the penultimate block depend on the input CLS only.
    # Changing its output after attention leaves these patch outputs unchanged.
    actual = first(seq)
    cls = finish(first, messages(first, seq[0], seq[1:]))
    rows = torch.stack([finish(last, messages(last, c, actual[1:])) for c in cls])
    native = read(last(actual)[0])
    y = read(rows)
    error = (native - y[-1,-1]).abs().max()
    return y, error


def forward(reader, pixels):
    visual = reader.visual
    x = visual.conv1(pixels).flatten(2).transpose(1, 2)
    x = torch.cat((visual.class_embedding.expand(len(x),1,-1), x), 1)
    seq = visual.ln_pre(x + visual.positional_embedding).transpose(0, 1)
    for layer in reader.blocks[:-2]:
        seq = layer(seq)
    def read(v):
        return F.normalize(visual.ln_post(v) @ visual.proj, dim=-1)
    return grid(*reader.blocks[-2:], seq, read)
