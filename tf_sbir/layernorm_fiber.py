"""Change the last MLP input on a sphere with two fixed CLIP readouts."""

import torch
from torch.nn import functional as F


def hidden_basis(projection, gain):
    """Null coordinates whose shifts preserve both the mean and LN numerator."""
    matrix = gain.detach().double().cpu()[:, None] * projection.detach().double().cpu()
    ones = torch.ones_like(matrix[:, :1])
    constraints = torch.cat((ones, matrix), dim=1)
    q, r = torch.linalg.qr(constraints, mode="complete")
    if r.diagonal().abs().min() < 1e-9:
        raise ValueError("Dependent readout constraints")
    basis = q[:, constraints.shape[1]:]
    assert (basis.T @ constraints).abs().max() < 1e-10
    return basis.to(projection)


def reject(x, unit):
    return x - (x * unit).sum(dim=1, keepdim=True) * unit


def orbit(state, reference, frozen_mlp, basis):
    """Nearest admissible state to reference, plus equal-distance causal controls.

    All returned deltas are perpendicular to the original MLP output. Preserving
    ||state|| thus preserves ||state + frozen_mlp|| as well.
    """
    normal = F.normalize(frozen_mlp @ basis)
    initial = reject(state @ basis, normal)
    target = reject(reference @ basis, normal)
    radius = initial.norm(dim=1, keepdim=True)
    unit = F.normalize(initial)
    target_length = target.norm(dim=1, keepdim=True)
    # A zero target gives no preferred direction on this sphere.
    desired = torch.where(target_length > 1e-8, F.normalize(target), unit)
    along = (desired * unit).sum(1, keepdim=True).clamp(-1, 1)
    tangent = desired - along * unit
    # Rotate the tangent in the fixed hidden coordinates and project it back.
    other = reject(reject(tangent.roll(73, dims=1), normal), unit)
    other = reject(other, F.normalize(tangent))
    fallback = other.norm(dim=1, keepdim=True) < 1e-8
    other = torch.where(fallback, -tangent, F.normalize(other) * tangent.norm(dim=1, keepdim=True))
    radial = (along - 1) * unit
    return {k: (radius * (radial + v)) @ basis.T for k, v in
            (("toward", tangent), ("away", -tangent), ("matched", other))}


class Fiber:
    def __init__(self, reader):
        self.layer = reader.blocks[-1]
        self.visual = reader.visual
        self.basis = hidden_basis(self.visual.proj, self.visual.ln_post.weight)

    def readout(self, x):
        return self.visual.ln_post(x) @ self.visual.proj

    def mlp(self, x):
        return self.layer.mlp(self.layer.ln_2(x))

    def transform(self, carrier, message, destination, control="toward", route="joint"):
        h = carrier + message
        frozen = self.mlp(h)
        reference = {"carrier": carrier, "message": message}[destination]
        delta = orbit(h, reference, frozen, self.basis)[control]
        return self.apply(h, frozen, delta, route)

    def apply(self, h, frozen, delta, route):
        if route == "joint":
            return F.normalize(self.readout(h + delta + self.mlp(h + delta)))
        if route == "skip":
            return F.normalize(self.readout(h + delta + frozen))
        if route == "mlp":
            return F.normalize(self.readout(h + self.mlp(h + delta)))
        raise ValueError(route)
