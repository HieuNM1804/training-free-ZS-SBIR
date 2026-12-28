"""Separate residual writes from causal cross-patch communication at a fixed depth."""

import torch
from torch.nn import functional as F

from tf_sbir.patch_relation_retrieval import relation_code


def start(reader, pixels):
    v = reader.visual
    x = v.conv1(pixels).flatten(2).transpose(1, 2)
    z = torch.cat((v.class_embedding.expand(len(x), 1, -1), x), dim=1)
    return v.ln_pre(z+v.positional_embedding).transpose(0, 1)


def finish(block, x):
    return x + block.mlp(block.ln_2(x))


def local(block, seq):
    """Exactly equivalent to a sequence of length 1 at each spatial site, including biases."""
    att = block.attn
    weight, bias = att.in_proj_weight.chunk(3)[2], att.in_proj_bias.chunk(3)[2]
    value = F.linear(block.ln_1(seq), weight, bias)
    return finish(block, seq+att.out_proj(value))


def capture(reader, seq, relations, depth=8, replay=False):
    """Fixed query input read elsewhere. No candidate can affect another candidate."""
    x = seq
    direct = torch.zeros_like(x)
    independent = seq[1:]
    pointwise, patches = independent, independent
    history = {}
    def save(tag, rows):
        history[tag] = relation_code(rows.transpose(0, 1), relations)
    save("input", independent)
    for i, layer in enumerate(reader.blocks[:depth], start=1):
        attention = layer.attention(layer.ln_1(x))
        direct = direct+attention
        z = x+attention
        x = finish(layer, z)
        save(f"attention{i}", z[1:])
        save(f"block{i}", x[1:])
        independent = local(layer, independent)
        pointwise = finish(layer, pointwise)
        patches = layer(patches)
    # These dropout-like readouts keep upstream computations intact. They are
    # observations of the original residual stream and are not causal path deletions.
    save("direct_attention", direct[1:])
    save("direct_mlp", (x-seq-direct)[1:])
    save("without_direct_attention", (x-direct)[1:])
    save("without_direct_mlp", (seq+direct)[1:])
    # Every block on these three paths received the intervened state.
    save("one_token", independent)
    save("only_mlp", pointwise)
    save("no_cls", patches)
    if replay:
        base = seq
        single = seq[1:].reshape(1, -1, seq.shape[-1])
        for block in reader.blocks[:depth]:
            base, single = block(base), block(single)
        full = relation_code(base[1:].transpose(0, 1), relations)
        isolated = relation_code(single.reshape_as(independent).transpose(0, 1), relations)
        errors = torch.stack(((full-history[f"block{depth}"]).abs().max(),
                              (isolated-history["one_token"]).abs().max()))
    else:
        errors = seq.new_zeros(2)
    return history, errors
