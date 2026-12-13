"""Separate common rotation from per-image response without observing the gallery."""

import torch
from torch.nn import functional as F

from tf_sbir.layernorm_fiber import reject


def move(u, v, direction):
    # Change only the orientation of an observed angular displacement.
    cosine = (u * v).sum(1, keepdim=True).clamp(-1., 1.)
    tangent = reject(v, u)
    trial = reject(direction, u)
    trial = torch.where(trial.norm(dim=1, keepdim=True) > 1e-8, trial, tangent)
    return F.normalize(cosine * u + tangent.norm(dim=1, keepdim=True) * F.normalize(trial))


def interventions(u, v, shift):
    # The parallel/perpendicular readouts are exact logit diagnostics prior to L2.
    delta = v - u
    axis = F.normalize(shift)
    different = delta - shift
    normal = reject(delta, axis)
    common = delta - normal
    return {"native": u, "reflect": v,
            "constant": u + shift, "residual": v - shift,
            "parallel": u + common, "perpendicular": u + normal,
            "constant-unit": F.normalize(u + shift), "residual-unit": F.normalize(v - shift),
            "perpendicular-unit": F.normalize(u + normal), "matched-mean": move(u, v, shift),
            "matched-residual": move(u, v, different), "matched-null": move(u, v, shift.roll(149, 1))}


def measurements(u, v, shift, words):
    trials = interventions(u, v, shift)
    d = v - u
    along = shift / shift.norm()
    energy = d.square().sum(1)
    word_delta = 100 * (d @ words.T)
    induced = 100 * (shift @ words.T)
    def effect(z):
        return 100 * ((trials[z] - u) @ words.T)
    residual = effect("residual")
    parallel = effect("parallel")
    normal = effect("perpendicular")
    matched = [k for k in trials if k.startswith("matched-")]
    check = max(float((residual + induced - word_delta).abs().max()),
                float((normal + parallel - word_delta).abs().max()),
                max(float(((trials[k] - u).norm(dim=1) - energy.sqrt()).abs().max()) for k in matched))
    assert check < 5e-5, check
    variance = lambda x: x.var(1, unbiased=False).mean()
    return {"max_error": check, "response_sq": float(energy.mean()),
            "fraction_aligned": float((d @ along.T).square().sum() / energy.sum()),
            "constant_r2": float(1 - (d - shift).square().sum() / energy.sum()),
            "logit_r2": float(1 - variance(residual) / variance(word_delta)),
            "parallel_logit_energy": float(variance(parallel) / variance(word_delta)),
            "mean_cos": float(F.cosine_similarity(d, shift).mean())}
