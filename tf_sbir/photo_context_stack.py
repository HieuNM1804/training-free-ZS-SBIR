"""Propagate each intervention through all eight blocks, always recomputing attention."""

import torch

from tf_sbir.patch_relation_retrieval import relation_code

# Every trajectory retains the native CLS update conditioned on its own input.
PATHS = ("both", "parallel", "full_mean", "full_fixed", "indirect", "neither",
         "only_mean", "only_fixed", "broadcast", "constant")


def route(seq, message, fixed, path):
    """First return value feeds the residual. Second feeds the normalized MLP."""
    a = message[1:]
    x = seq[1:]
    z = x+a
    mean = x+a.mean(0, keepdim=True)
    common = x+fixed
    residual, mlp = {"both": (z, z), "parallel": (z, x), "full_mean": (z, mean),
                     "full_fixed": (z, common), "indirect": (x, z), "neither": (x, x),
                     "only_mean": (x, mean), "only_fixed": (x, common),
                     "broadcast": (mean, mean), "constant": (common, common)}[path]
    cls = seq[:1]+message[:1]
    return torch.cat((cls, residual)), torch.cat((cls, mlp))


def forward(reader, seq, fixed, depth, paths):
    states = [seq]*len(paths)
    for i, layer in enumerate(reader.blocks[:depth]):
        joined = torch.cat(states, dim=1)
        writes = layer.attention(layer.ln_1(joined)).chunk(len(paths), 1)
        residual, mlp = zip(*(route(x, a, fixed[i], name)
                              for x, a, name in zip(states, writes, paths, strict=True)), strict=True)
        stacked = torch.cat(residual, 1) + layer.mlp(layer.ln_2(torch.cat(mlp, 1)))
        states = stacked.chunk(len(paths), 1)
    return states


def trace(reader, seq, grid, fixed, depth=8, replay=False):
    states = forward(reader, seq, fixed, depth, PATHS)
    rows = torch.cat([x[1:].transpose(0, 1) for x in states])
    values = dict(zip(PATHS, relation_code(rows, grid).chunk(len(states)), strict=True))
    err = seq.new_zeros(2)
    if replay:
        base, plain = seq, seq[1:]
        for layer in reader.blocks[:depth]:
            base = layer(base)
            plain = plain+layer.mlp(layer.ln_2(plain))
        for i, (x, name) in enumerate(((base[1:], "both"), (plain, "neither"))):
            actual = relation_code(x.transpose(0, 1), grid)
            err[i] = (values[name]-actual).abs().max()
    return values, err
