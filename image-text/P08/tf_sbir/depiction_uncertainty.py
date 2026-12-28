"""Estimate uncertainty of noun contrasts from the final block of a single frozen depiction."""

import math

import torch
from torch.nn import functional as F


def contrast_variance(local_logits, masses, *, mean_of_parts=False):
    """Return Var[logit(c) - logit(d)] for a location or for a weighted mean of locations."""
    centered = local_logits - (local_logits * masses[:, :, None]).sum(1, keepdim=True)
    if mean_of_parts:
        # With equal masses this is the usual sample covariance divided by the number of parts.
        weights = masses.square() / (1 - masses.square().sum(1, keepdim=True)).clamp_min(1e-8)
    else:
        weights = masses
    centered = centered * weights.sqrt()[:, :, None]
    covariance = centered.transpose(1, 2) @ centered
    diagonal = covariance.diagonal(dim1=1, dim2=2)
    contrast = diagonal[:, :, None] + diagonal[:, None, :] - 2 * covariance
    return contrast.clamp_min(0)


def integrate(mu, variance):
    # Lu, Ie and Sha, eq. 11 and the renormalization in eq. 15.
    gap = mu[:, None, :] - mu[:, :, None]
    expected = -torch.logsumexp(gap / (1 + (math.pi / 8) * variance).sqrt(), dim=2)
    return expected.softmax(1)


def match_entropy(mu, target):
    target_entropy = -(target * target.clamp_min(1e-30).log()).sum(1, keepdim=True)
    low = torch.zeros_like(target_entropy)
    high = torch.full_like(low, 256.)
    for _ in range(27):
        inverse_temperature = (low + high) / 2
        logp = (inverse_temperature * mu).log_softmax(1)
        entropy = -(logp.exp() * logp).sum(1, keepdim=True)
        low = torch.where(entropy > target_entropy, inverse_temperature, low)
        high = torch.where(entropy > target_entropy, high, inverse_temperature)
    return (((low + high) / 2) * mu).softmax(1)


def posteriors(mu, local_logits, masses, controls):
    result = {"base": mu.softmax(1)}
    for scale, use_mean in (("location", False), ("mean", True)):
        variance = contrast_variance(local_logits, masses, mean_of_parts=use_mean)
        p = integrate(mu, variance)
        result[scale] = p
        if scale not in controls:
            continue
        result[scale + "_entropy"] = match_entropy(mu, p)
        # Keep the spectrum and magnitudes. Reassign the axes to different noun contrasts.
        shift = (mu.shape[1] + 1) // 2
        result[scale + "_shuffled"] = integrate(mu, variance.roll((shift, shift), (1, 2)))
        k = mu.shape[1]
        average = variance.sum(dim=(1, 2))[:, None] / (k * (k - 1))
        result[scale + "_isotropic"] = (mu / (1 + (math.pi / 8) * average).sqrt()).softmax(1)
    return result


class NounLogits:
    def __init__(self, model, sketch_words):
        self.sketch_words = F.normalize(sketch_words.float(), dim=1)
        eye = torch.eye(len(model.domain), dtype=model.domain.dtype, device=model.domain.device)
        domain = eye - model.domain @ model.domain.T
        common = eye - model.common @ model.common.T
        self.linear = domain @ common @ (model.input_basis * model.input_scale)
        self.atoms = model.atoms

    def read(self, family, native, displacements, masses, controls, reference_log_probability):
        if family == "raw":
            # A softmax log probability keeps every original pairwise logit gap.
            # Use the already computed head to preserve its exact minibatch numerics.
            mu = reference_log_probability
            projected = 100 * (displacements @ self.sketch_words.T)
            return posteriors(mu, projected, masses, controls)

        support, beta = {"b1_wide": (601, 10), "b1_sparse": (16, 30)}[family]
        image = native.double() @ self.linear
        unit = F.normalize(image, dim=1)
        mu = beta * (unit @ self.atoms.T)
        # Analytic directional change of normalize(image) for each patch contribution.
        # This calculation never differentiates through CLIP and never changes the input image.
        delta = displacements @ self.linear.float()
        u = unit.float()[:, None, :]
        delta = (delta - (delta * u).sum(2, keepdim=True) * u) / image.norm(dim=1)[:, None, None].float()
        projected = beta * (delta @ self.atoms.float().T)
        if support == mu.shape[1]:
            return posteriors(mu.float(), projected, masses, controls)

        chosen, ids = mu.topk(support, dim=1)
        restricted = projected.gather(2, ids[:, None, :].expand(-1, projected.shape[1], -1))
        values = posteriors(chosen.float(), restricted, masses, controls)
        return {key: native.new_zeros(mu.shape).scatter_(1, ids, p) for key, p in values.items()}
