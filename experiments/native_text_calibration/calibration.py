"""Match a categorical distribution's entropy without changing native word order."""
import torch


def entropy(logits):
    log_probs = logits.log_softmax(-1)
    return -(log_probs.exp() * log_probs).sum(-1, keepdim=True)


def entropy_matched_posterior(native_logits, target_entropy, initial_scale):
    native_logits = native_logits - native_logits.max(-1, keepdim=True).values
    high = torch.full_like(target_entropy, initial_scale)
    low = torch.zeros_like(high)
    for _ in range(16):
        too_flat = entropy(high * native_logits) > target_entropy
        if not bool(too_flat.any()):
            break
        high = torch.where(too_flat, 2 * high, high)
    assert (entropy(high * native_logits) <= target_entropy + 1e-12).all()
    for _ in range(45):
        mid = (low + high) / 2
        too_flat = entropy(mid * native_logits) > target_entropy
        low = torch.where(too_flat, mid, low)
        high = torch.where(too_flat, high, mid)
    scale = (low + high) / 2
    return (scale * native_logits).softmax(-1), scale.squeeze(-1)


def assign_weights_by_rank(reference_posterior, native_logits):
    sorted_mass = reference_posterior.sort(dim=-1, descending=True).values
    order = native_logits.argsort(dim=-1, descending=True, stable=True)
    return torch.empty_like(reference_posterior).scatter_(1, order, sorted_mass)
