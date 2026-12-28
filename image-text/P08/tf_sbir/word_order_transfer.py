"""Exchange the identity of the first word, residual order and mass within each image."""

from itertools import product

import torch

AXES = ("sketch_first", "sketch_rest", "sketch_mass", "photo_first", "photo_rest", "photo_mass")
CORNERS = tuple(product((0, 1), repeat=3))


def rearrange(first, order, masses):
    """Use a selected winner, preserve relative order of the others and assign sorted masses.

    All three inputs have the same vocabulary and refer to the same image.
    Tied words use dictionary index. This diagnostic never uses a class label.
    """
    if not (first.shape == order.shape == masses.shape) or first.ndim != 2:
        raise ValueError("Expected aligned [images, words] tensors")
    top = first.argmax(dim=1, keepdim=True)
    perm = order.scatter(1, top, torch.inf).argsort(dim=1, descending=True, stable=True)
    return torch.empty_like(masses).scatter_(1, perm, masses.sort(dim=1, descending=True).values)


def exchange(logits):
    """The two endpoints are the unmodified native and intervened probability vectors."""
    if logits.ndim != 3 or logits.shape[0] != 2 or not torch.isfinite(logits).all():
        raise ValueError("Expected two finite logit tables")
    p = logits.log_softmax(-1).exp()
    views = {}
    for a, b, c in CORNERS:
        views[a, b, c] = rearrange(logits[a], logits[b], p[c])
    for k in range(2):
        torch.testing.assert_close(views[k, k, k], p[k], rtol=0, atol=0)
    return views


def entropy(logits):
    log = logits.log_softmax(dim=-1)
    return -(log.exp()*log).sum(dim=-1, keepdim=True)


def restore_entropy(native, changed, steps=40):
    """ZAEC control (arXiv:2608.05945). Reduce sharpness only where entropy fell.

    Search inverse temperature in [0, 1]. A constant logit has maximal entropy.
    Uses no class labels, cross-image references or gradient descent.
    """
    if native.shape != changed.shape or native.ndim != 2:
        raise ValueError("Expected two equally sized image-by-word matrices")
    if not (torch.isfinite(native).all() and torch.isfinite(changed).all()):
        raise ValueError("Non-finite logit")
    x = changed.double()
    target, now = entropy(native.double()), entropy(x)
    reduce = now < target
    lower, upper = torch.zeros_like(now), torch.ones_like(now)
    for _ in range(steps):
        mid = (lower+upper)*.5
        too_sharp = entropy(mid*x) < target
        lower, upper = torch.where(too_sharp, lower, mid), torch.where(too_sharp, mid, upper)
    scale = torch.where(reduce, (upper+lower)*.5, torch.ones_like(now))
    result = scale*x
    error = (entropy(result)-torch.maximum(now, target)).abs()
    prob = torch.where(reduce, result.log_softmax(-1).exp().to(changed.dtype),
                       changed.log_softmax(-1).exp())
    return prob, scale, error
