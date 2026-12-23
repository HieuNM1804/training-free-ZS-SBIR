"""Single-block interchange interventions on the native frozen CLIP encoder."""
import torch
from torch.nn import functional as F


def read_with_state(visual, tokens, donor):
    block = visual.transformer.resblocks[-1]
    mixed = torch.cat((donor[:, None], tokens[:, 1:]), dim=1).permute(1, 0, 2)
    normalized = block.ln_1(mixed)
    attention = block.attn(normalized[:1], normalized, normalized, need_weights=False)[0][0]
    state = donor + attention
    final = state + block.mlp(block.ln_2(state))
    feature = F.normalize((visual.ln_post(final) @ visual.proj).float(), dim=1)
    return feature, final


def projected(visual, state):
    return F.normalize((visual.ln_post(state) @ visual.proj).float(), dim=1)


def belief(feature, bank):
    return (100 * (feature @ bank.T)).log_softmax(1)


def prediction_regret(original, intervened):
    return (original.exp() * (original - intervened)).sum(1)


def agreement(q, g, q_changed, g_changed, drawing, photo):
    q0, g0 = belief(q, drawing), belief(g, photo)
    regret = prediction_regret(q0, belief(q_changed, drawing))
    regret += prediction_regret(g0, belief(g_changed, photo))
    return -regret
