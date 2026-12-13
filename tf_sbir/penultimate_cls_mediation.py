"""A readout-preserving intervention at block 11 with explicit paths through block 12."""

import torch
from torch.nn import functional as F

from tf_sbir.layernorm_fiber import reject


def components(layer, seq):
    x = layer.ln_1(seq).transpose(0, 1)
    a = layer.attn
    qw, kw, vw = a.in_proj_weight.chunk(3)
    qb, kb, vb = a.in_proj_bias.chunk(3)
    n = len(x)
    query = F.linear(x[:, :1], qw, qb).reshape(n, 12, 1, 64)
    key = F.linear(x, kw, kb).reshape(n, 50, 12, 64).transpose(1, 2)
    val = F.linear(x, vw).reshape(n, 50, 12, 64).transpose(1, 2)
    weights = ((query @ key.transpose(2, 3)) / 8).softmax(3)
    self_only = (weights[:, :, :, :1] @ val[:, :, :1]).flatten(1)
    carrier = seq[0] + a.out_proj(self_only + vb)
    message = F.linear((weights[:, :, :, 1:] @ val[:, :, 1:]).flatten(1), a.out_proj.weight)
    return carrier, message, weights[:, :, 0, 1:]


def intervention(fiber, c, m):
    h = c + m
    f = fiber.mlp(h)
    B = fiber.basis
    n = F.normalize(f @ B)
    u = reject(h @ B, n)
    a = F.normalize(reject(c @ B, n))
    delta = -2 * reject(u, a)
    # Equal chord length with a tangent unrelated to the spatial message.
    axis = F.normalize(u)
    tangent = reject(delta, axis)
    scrambled = reject(reject(tangent.roll(73, 1), n), axis)
    other = F.normalize(reject(scrambled, F.normalize(tangent)))
    wrong = delta - tangent + other * tangent.norm(dim=1, keepdim=True)
    d, w = delta @ B.T, wrong @ B.T
    err = [((d.norm(dim=1) - w.norm(dim=1)) / h.norm(dim=1)).abs().max()]
    for v in (d, w):
        for x in (h, h + f):
            err.append((fiber.readout(x + v) - fiber.readout(x)).abs().max())
    df = fiber.mlp(h + d) - f
    return {"base": h + f, "direct": h + f + d, "mlp": h + f + df,
            "whole": h + d + f + df, "wrong": h + w + fiber.mlp(h + w)}, torch.stack(err).max()


def forward(reader, pen, last, pixels):
    visual = reader.visual
    x = visual.conv1(pixels).flatten(2).transpose(1, 2)
    x = torch.cat((visual.class_embedding.expand(len(x), 1, -1), x), 1)
    seq = visual.ln_pre(x + visual.positional_embedding).transpose(0, 1)
    for layer in reader.blocks[:-2]:
        seq = layer(seq)
    c, m, _ = components(pen.layer, seq)
    states, error = intervention(pen, c, m)
    # Parallel token updates leave block-11 patch outputs unchanged under a CLS-only intervention.
    plain = pen.layer(seq)
    error = torch.maximum(error, (plain[0] - states["base"]).abs().max())
    outputs = {}
    def read(k, a, b):
        h = a + b
        outputs[k] = F.normalize(last.readout(h + last.mlp(h)))
    c0, m0, p0 = components(last.layer, plain)
    read("base", c0, m0)
    for key in ("whole", "direct", "mlp", "wrong"):
        x = torch.cat((states[key].unsqueeze(0), plain[1:]), 0)
        cc, mm, p = components(last.layer, x)
        read(key, cc, mm)
        if key == "whole":
            read("carrier", cc, m0)
            read("attention", c0, mm)
            outputs["visual"] = F.normalize(mm @ visual.proj)
            outputs["changes"] = torch.stack(((cc - c0).norm(dim=1), (mm - m0).norm(dim=1),
                     (p - p0).abs().sum(2).mean(1), F.cosine_similarity(m0, mm)), dim=1)
            native = F.normalize(last.readout(last.layer(x)[0]))
            error = torch.maximum(error, (native - outputs[key]).abs().max())
    return outputs, error
