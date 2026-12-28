"""Fixed reference photo confidence profiles, independent of every test collection."""

import torch


VARIANTS = ("base", "own", "reference", "own_before", "reference_before")
ARMS = ("native", "locked")
KEYS = tuple(f"{arm}_{key}" for arm in ARMS for key in VARIANTS)


def profile(calibration):
    """Mean order statistics of probabilities, one vote per seen photo row."""
    if calibration.ndim!=2 or not len(calibration):
        raise ValueError("Expected a nonempty matrix")
    if not torch.isfinite(calibration).all() or calibration.min()<0 or (calibration.sum(1)-1).abs().max()>1e-5:
        raise ValueError("Invalid probabilities")
    return calibration.double().sort(dim=1, descending=True).values.mean(0).to(calibration)


def assign(photo, spectrum):
    """Assign a decreasing probability profile to the photo's own noun order."""
    if spectrum.shape not in (photo.shape, photo.shape[1:]) or photo.ndim!=2:
        raise ValueError("Incompatible vocabulary or number of rows")
    if (spectrum[..., :-1]<spectrum[..., 1:]).any():
        raise ValueError("Expected a descending profile")
    order = photo.argsort(dim=1, descending=True, stable=True)
    return torch.empty_like(photo).scatter_(1, order, spectrum.expand_as(photo))


def conditions(photo, before, seen, seen_before):
    """Every arm uses the same final ordering for the current photo."""
    return dict(own=photo, reference=assign(photo, profile(seen)),
                own_before=assign(photo, before.sort(dim=1, descending=True).values),
                reference_before=assign(photo, profile(seen_before)))
