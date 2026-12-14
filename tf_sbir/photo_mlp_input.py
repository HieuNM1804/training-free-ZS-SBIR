"""Activate immediate and direct attention effects separately on otherwise native layer inputs."""

import torch
from torch.nn import functional as F

from tf_sbir.patch_relation_retrieval import relation_code


def inputs(block, x):
    norm = block.ln_1(x)
    message = block.attention(norm)
    a = block.attn
    own = a.out_proj(F.linear(norm, a.in_proj_weight.chunk(3)[2], a.in_proj_bias.chunk(3)[2]))
    return message, own


def readouts(block, x):
    """a, b respectively indicate direct attention and MLP seeing current attention.

    The two other controls substitute a local value or a shared patch message only
    at the MLP input. They leave the direct attention path intact.
    """
    message, own = inputs(block, x)
    z = x+message
    mean = message[1:].mean(0, keepdim=True).expand_as(message)
    y = torch.cat([z, x, x+own, x+mean], dim=1)
    observed, previous, isolated, common = block.mlp(block.ln_2(y)).chunk(4, dim=1)
    values = {"both": z+observed, "parallel": z+previous, "indirect": x+observed,
              "neither": x+previous, "local": z+isolated, "mean": z+common}
    return values


def trace(reader, seq, grid, depth=8, replay=False):
    out, error = {}, seq.new_zeros(())
    current = seq
    for i, layer in enumerate(reader.blocks[:depth], 1):
        values = readouts(layer, current)
        if replay:
            expected = layer(current)
            error = torch.maximum(error, (expected-values["both"]).abs().max())
        current = values["both"]
        # Batch the six conditions for a common reduction. Only the original state propagates.
        rows = torch.cat([z[1:].transpose(0, 1) for z in values.values()])
        columns = relation_code(rows, grid).chunk(len(values))
        out.update({f"{key}{i}": desc for key, desc in zip(values, columns, strict=True)})
    return out, error
