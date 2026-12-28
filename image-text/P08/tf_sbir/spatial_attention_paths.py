"""Remove only spatial variation in either residual branch of each block."""

import torch

from tf_sbir.patch_relation_retrieval import relation_code

PATHS = ("full", "direct", "through", "mean")


def step(layer, states):
    """Keep the current image's spatial mean, the CLS update and all affine offsets."""
    joined = torch.cat(states, dim=1)
    a = layer.attention(layer.ln_1(joined))
    shared = torch.cat((a[:1], a[1:].mean(0, keepdim=True).expand_as(a[1:])))
    full = (joined+a).chunk(4, dim=1)
    mean = (joined+shared).chunk(4, dim=1)
    direct = torch.cat((full[0], full[1], mean[2], mean[3]), dim=1)
    before = torch.cat((full[0], mean[1], full[2], mean[3]), dim=1)
    return (direct+layer.mlp(layer.ln_2(before))).chunk(4, dim=1)


def trace(reader, seq, grid, depth=8, replay=False):
    states = (seq,)*4
    for block in reader.blocks[:depth]:
        states = step(block, states)
    rows = torch.cat([v[1:].transpose(0, 1) for v in states])
    out = dict(zip(PATHS, relation_code(rows, grid).chunk(4), strict=True))
    out["input"] = relation_code(seq[1:].transpose(0, 1), grid)
    err = seq.new_zeros(())
    if replay:
        z = seq
        for layer in reader.blocks[:depth]:
            z = layer(z)
        err = (out["full"]-relation_code(z[1:].transpose(0, 1), grid)).abs().max()
    return out, err
