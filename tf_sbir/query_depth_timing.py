"""At what depth does content in CLS help its final question to the same fixed patch table?"""

import torch
from torch.nn import functional as F

from tf_sbir.last_query_specificity import project


def timed_queries(reader,pixels):
    visual = reader.visual
    x = visual.conv1(pixels).flatten(2).transpose(1,2)
    x = torch.cat((visual.class_embedding.expand(len(x),1,-1),x),1)
    seq = visual.ln_pre(x+visual.positional_embedding).transpose(0,1)
    states = [seq[0]]
    for layer in reader.blocks[:-1]:
        # Save CLS immediately before and after this layer's MLP using original model operators.
        def save(module,inputs):
            states.append(inputs[0][0])
        hook = layer.ln_2.register_forward_pre_hook(save)
        try:
            seq = layer(seq)
        finally:
            hook.remove()
        states.append(seq[0])
    last = reader.blocks[-1]
    qw = last.attn.in_proj_weight.chunk(3)[0]
    qb = last.attn.in_proj_bias.chunk(3)[0]
    q = F.linear(last.ln_1(torch.stack(states)),qw,qb)
    return q,seq


def scores(reader,q,seq,mean):
    indexed = torch.stack((q,mean[:,None].expand_as(q)),1)
    return project(reader,indexed.flatten(0,1),seq).reshape(len(q),2,q.shape[1],-1)
