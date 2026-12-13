"""Resolve each CLS patch message into nested attention contrasts."""

import torch
from torch.nn import functional as F
from tf_sbir.layernorm_fiber import reject


def nested(weights, values, out_weight):
    # Keep the exact CLS self-attention and per-head patch mass. No input edits.
    mass = weights.sum(dim=2, keepdim=True)
    conditional = weights / mass.clamp_min(1e-30)
    shared = conditional.mean(1, keepdim=True)
    def read(a):
        pool = (a.unsqueeze(2) @ values).squeeze(2)
        return F.linear(pool.flatten(1), out_weight)
    flat = read(mass.expand_as(weights) / weights.shape[-1])
    consensus = read(mass * shared)
    full = read(weights)
    misaligned = read(mass * shared.roll(17, 2))
    return {"uniform": flat, "consensus": consensus, "shifted": misaligned, "full": full}


def components(x):
    m, u, s = x["m"], x["uniform"], x["consensus"]
    return {"all": m, "uniform": u, "selective": m - u, "common": s - u,
            "specific": m - s, "consensus": s, "misaligned": m - x["shifted"]}


def reflect(fiber, c, m, part, matched=False):
    h = c + m
    f = fiber.mlp(h)
    B = fiber.basis
    n = F.normalize(f @ B)
    z = reject(h @ B, n)
    axis = F.normalize(reject((h - part) @ B, n))
    delta = -2 * reject(z, axis)
    reference = -2 * reject(z, F.normalize(reject(c @ B, n)))
    if matched:
        # Specify the same geodesic distance as the original CLS reflection.
        # Use the tangent from removing just this component.
        unit = F.normalize(z)
        tangent = reject(delta, unit)
        target = reject(reference, unit)
        radial = reference - target
        trial = radial + target.norm(dim=1, keepdim=True) * F.normalize(tangent)
        delta = torch.where(tangent.norm(dim=1, keepdim=True) > 1e-6, trial, reference)
    step = delta @ B.T
    measure = torch.stack((delta.norm(dim=1), reference.norm(dim=1),
                           F.cosine_similarity(delta, reference)), dim=1)
    errors = [(fiber.readout(h + step) - fiber.readout(h)).abs().max(),
              (fiber.readout(h + f + step) - fiber.readout(h + f)).abs().max()]
    if matched:
        errors.append(((measure[:, 0] - measure[:, 1]) / h.norm(dim=1)).abs().max())
    error = torch.stack(errors).max()
    return fiber.apply(h, f, step, "joint"), measure, error
