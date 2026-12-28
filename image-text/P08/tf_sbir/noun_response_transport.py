"""Compare public-word responses against the same fixed, unlabeled reference images."""

import torch


def centered_response(image, words):
    logits = 100 * (image @ words.T)
    return logits - logits.mean(1, keepdim=True)


def reference(images, words):
    ordered = {
        role: centered_response(images, text).T.contiguous().sort(dim=1).values
        for role, text in words.items()
    }
    # The equal-weight 1-D Wasserstein barycenter averages quantiles at each rank.
    ordered["common"] = torch.stack([v.mean(0) for v in ordered.values()]).mean(0)[None]
    return ordered


def transfer(response, source, target, mode):
    x = response.T.contiguous()
    target = target.expand_as(source)
    if mode == "location":
        out = x + (target.mean(1) - source.mean(1))[:, None]
    elif mode == "affine":
        scale = target.std(1) / source.std(1).clamp_min(1e-6)
        out = (x - source.mean(1, keepdim=True)) * scale[:, None] + target.mean(1, keepdim=True)
    elif mode == "quantile":
        high = torch.searchsorted(source, x).clamp(1, source.shape[1] - 1)
        low = high - 1
        x0, x1 = source.gather(1, low), source.gather(1, high)
        y0, y1 = target.gather(1, low), target.gather(1, high)
        fraction = ((x - x0) / (x1 - x0).clamp_min(1e-7)).clamp(0, 1)
        out = y0 + fraction * (y1 - y0)
        # Extrapolate beyond reference support without tying previously distinct extrema.
        n = source.shape[1]
        i, j = n // 10, n - 1 - n // 10
        scale = ((target[:, j] - target[:, i]) / (source[:, j] - source[:, i]).clamp_min(1e-6))[:, None]
        out = torch.where(x < source[:, :1], target[:, :1] + (x - source[:, :1]) * scale, out)
        out = torch.where(x > source[:, -1:], target[:, -1:] + (x - source[:, -1:]) * scale, out)
    else:
        raise ValueError(mode)
    return out.T.contiguous()


def read(p, native, bank, role, target, mode, misplaced=False):
    source, dest = bank[role], bank[target]
    if misplaced:
        source, dest = source.roll(301, 0), dest.roll(301, 0)
    changed = transfer(native, source, dest, mode)
    # Preserve any independent, per-image contribution from the frozen patch readout.
    return (p.clamp_min(1e-30).log() + changed - native).softmax(1)
