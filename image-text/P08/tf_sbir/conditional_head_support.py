"""Factor patch support through stochastic assignment to frozen final attention heads."""

import torch
from torch.nn import functional as F
from tf_sbir.patch_cue_coupling import overlap


def channel(layer, tokens):
    # Only the actual CLS-to-position attention weights enter the channel.
    att = layer.attn
    x = layer.ln_1(tokens).transpose(0, 1)
    wq, wk, _ = att.in_proj_weight.chunk(3)
    bq, bk, _ = att.in_proj_bias.chunk(3)
    q = F.linear(x[:, :1], wq, bq).reshape(len(x), 12, 1, 64)
    k = F.linear(x, wk, bk).reshape(len(x), 50, 12, 64).transpose(1, 2)
    a = ((q @ k.transpose(2, 3)) / 8).softmax(3)[:, :, 0, 1:]
    return a / a.sum(1, keepdim=True).clamp_min(1e-35)


def joint_weights(mass, assignment):
    native = mass[:, None, :] * assignment
    # Negative control. Move the conditional distributions by half of the
    # cumulative patch probability, splitting atoms when necessary.
    order = torch.arange(mass.shape[1], device=mass.device)
    coupling = overlap(mass.double(), order, .5).to(mass)
    shifted = assignment @ coupling
    return native, shifted


def support(mass, patch, assignment):
    joint, shifted = joint_weights(mass, assignment)
    probability = (mass[:, :, None] * patch).sum(1)
    root = probability.clamp_min(1e-35).sqrt()
    observed = (mass[:, :, None] * patch.sqrt()).sum(1) / root
    values = {"observed": observed}
    errors = [(joint.sum(2) - shifted.sum(2)).abs().max()]
    for key, x in (("head", joint), ("shift", shifted)):
        errors.append((x.sum(1) - mass).abs().max())
        marginal = x.sum(2, keepdim=True)
        coarse = (marginal * (x @ patch)).clamp_min(0).sqrt().sum(1) / root
        values[key] = coarse
        values["within_" + key] = observed / coarse.clamp_min(1e-30)
        errors.extend([(observed - coarse).max(), (coarse - 1).max()])
    return values, torch.stack(errors).max()


def from_image(reader, pixels, words, evidence):
    endpoints = []
    hook = reader.blocks[-1].ln_1.register_forward_pre_hook(lambda m, x: endpoints.append(x[0]))
    try:
        _, u, delta, raw, err = evidence.decompose(reader, pixels)
    finally:
        hook.remove()
    assert len(endpoints) == 1
    assignment = channel(reader.blocks[-1], endpoints[0])
    length = delta.norm(dim=2)
    amount = length.sum(1, keepdim=True).clamp_min(1e-20)
    mass = length / amount
    direction = F.normalize(raw, dim=2)
    local = u[:, None] + amount[:, :, None] * (direction - (mass[:, :, None] * direction).sum(1, keepdim=True))
    patch = (100 * (local @ words.T)).softmax(2)
    weights, error = support(mass, patch, assignment)
    return weights, max(float(error), float(err))
