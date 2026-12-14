"""Decompose finite interactions of two consecutive patch transmissions, with no gradients."""

import torch

from tf_sbir.successive_patch_writes import messages, finish


PARTS = ("attention", "mlp", "layernorm", "l2", "total", "native", "early", "late", "base")


def mixed(x):
    """Difference in the value of the early write when late transmission is absent vs present."""
    return (x[1,0] - x[0,0]) - (x[1,1] - x[0,1])


def attribute(h, f, post, proj):
    """h is the input to the last MLP. f is its actual update under each intervention."""
    h, f = h.double(), f.double()
    gain = post.weight.double()
    bias = post.bias.double() @ proj.double()

    def numerator(x):
        return ((x - x.mean(-1, keepdim=True)) * gain) @ proj.double()

    state = h + f
    sd = (state.var(-1, keepdim=True, unbiased=False) + post.eps).sqrt()
    raw = numerator(state)
    pre = raw / sd + bias
    norm = pre.norm(dim=-1, keepdim=True)
    u = pre / norm
    # Retain actual denominators from the unmodified pass for the two direct terms.
    direct = numerator(mixed(h)) / (sd[1,1] * norm[1,1])
    response = numerator(mixed(f)) / (sd[1,1] * norm[1,1])
    # Split the denominator effect equally over the two possible release orders.
    both = mixed(u)
    only_sd = mixed(pre / norm[1,1])
    only_norm = mixed((raw / sd[1,1] + bias) / norm)
    fixed = direct + response
    ly = ((only_sd - fixed) + (both - only_norm)) / 2
    l2 = ((only_norm - fixed) + (both - only_sd)) / 2
    return torch.stack((direct, response, ly, l2, both, u[1,1],
                        u[1,0] - u[0,0], u[0,1] - u[0,0], u[0,0]), dim=1)


def forward(reader, pixels):
    visual = reader.visual
    x = visual.conv1(pixels).flatten(2).transpose(1, 2)
    x = torch.cat((visual.class_embedding.expand(len(x),1,-1), x), 1)
    seq = visual.ln_pre(x + visual.positional_embedding).transpose(0, 1)
    for layer in reader.blocks[:-2]:
        seq = layer(seq)
    first, last = reader.blocks[-2:]
    patches = first(seq)[1:]
    cls = finish(first, messages(first, seq[0], seq[1:])[[0,2]])
    h = torch.stack([messages(last, c, patches)[[0,2]] for c in cls])
    f = last.mlp(last.ln_2(h))
    return attribute(h, f, visual.ln_post, visual.proj)
