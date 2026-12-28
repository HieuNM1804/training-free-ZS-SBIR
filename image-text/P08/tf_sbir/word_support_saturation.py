"""Distinguish spatial consistency from saturation in a frozen visual word readout."""

import math

import torch
from torch.nn import functional as F


def one_vs_rest(scores):
    """Log odds against all other names, including for saturated float32 winners."""
    logits = scores.double()
    maximum = logits.argmax(-1, keepdim=True)
    total = logits.logsumexp(-1, keepdim=True)
    rest = logits.scatter(-1, maximum, -torch.inf).logsumexp(-1, keepdim=True)
    # Outside the maximum, no term can exceed half of the partition.
    logp = (logits - total).scatter(-1, maximum, -math.inf)
    other = total + torch.log1p(-logp.exp())
    return logits - other.scatter(-1, maximum, rest)


def log_bc(log_mass, log_weight):
    """Log affinity between a and normalize(a * weight), over patch positions."""
    return (log_mass + .5 * log_weight).logsumexp(1) - .5 * (log_mass + log_weight).logsumexp(1)


def response(logits, mass):
    """Two support profiles, plus diagnostics under isolated prior changes."""
    log_mass = mass.double().log().unsqueeze(2)
    z = one_vs_rest(logits)
    lp = F.logsigmoid(z)
    observed = log_bc(log_mass, lp)
    exclusive = log_bc(log_mass, z)
    # d log BC / d bias = .5 * (E_{a*p} p - E_{a*sqrt(p)} p)
    derivative = .5 * (((log_mass + lp).softmax(1) -
                       (log_mass + .5 * lp).softmax(1)) * lp.exp()).sum(1)
    return dict(observed=observed, exclusive=exclusive, derivative=derivative,
                mass=(log_mass + lp).logsumexp(1).exp()), z


def audit(mass, logits, fields, z):
    a = mass.double().log().unsqueeze(2)
    # Isolated interventions change one noun's logit by log(2) at every location.
    # Check the closed form against actual recomputation on the top aggregate noun.
    winner = fields["mass"].argmax(1)
    mask = F.one_hot(winner, logits.shape[-1]).double()[:, None, :]
    delta = math.log(2.)
    shifted = one_vs_rest(logits.double() + delta * mask)
    def selected(x):
        return x.gather(1, winner[:, None])
    actual = log_bc(a, F.logsigmoid(shifted))
    predicted = log_bc(a, F.logsigmoid(z + delta))
    e = 1e-4
    empirical = (log_bc(a, F.logsigmoid(z + e)) - log_bc(a, F.logsigmoid(z - e))) / (2 * e)
    return dict(prior=float(selected(actual - predicted).abs().max()),
                invariant=float(selected(log_bc(a, shifted) - fields["exclusive"]).abs().max()),
                derivative=float((fields["derivative"] - empirical).abs().max()),
                order=float((fields["exclusive"] - fields["observed"]).clamp_min(0).max()),
                minimum_derivative=float(fields["derivative"].min()))


def capture(reader, x, words, evidence):
    _, u, deltas, raw, _ = evidence.decompose(reader, x)
    size = deltas.norm(dim=2)
    total = size.sum(1, keepdim=True).clamp_min(1e-20)
    mass = size / total
    v = F.normalize(raw, dim=2)
    centered = v - (mass.unsqueeze(-1) * v).sum(1, keepdim=True)
    logits = 100 * ((u[:, None] + total[:, :, None] * centered) @ words.T)
    fields, z = response(logits, mass)
    return fields, mass, logits, z
