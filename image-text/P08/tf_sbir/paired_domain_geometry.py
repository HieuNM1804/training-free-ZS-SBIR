"""Post-retrieval tests using all pairs of distinct source photos, never used to score a gallery."""

import torch


COLUMNS = ("contrast", "preference_abs", "contrast_win", "own_both", "same_choice",
           "reverse_both", "one_way", "shifted_one_way", "preference_sq", "shift_sq",
           "remaining_sq", "shift_times_preference", "shifted_both", "shifted_same_choice")


def split_margins(left, right):
    """left = S_ii - S_ij and right = S_jj - S_ji for an ordered pair."""
    return (left + right) / 2, (left - right) / 2


def win(x):
    return (x > 0).float() + .5 * (x == 0).float()


def measures(left, right, shift):
    """Expected rates under independent fair tie-breaking of each query's choice."""
    contrast, bias = split_margins(left, right)
    a, b = win(left), win(right)
    c, d = win(left - shift), win(right + shift)
    return (contrast, bias.abs(), win(contrast), a*b, a+b-2*a*b, (1-a)*(1-b), a, c, bias.square(),
            shift.square(), (bias-shift).square(), bias*shift, c*d, c+d-2*c*d)


def analyze(paired_scores, sources, classes, offset, batch=512):
    """Average over all ordered pairs, conditional on same class or different classes.

    Each row is one sketch with a matched photo. Repeated depictions retain their
    original multiplicity. The offset is a diagnostic value per candidate photo.
    """
    n = len(sources)
    assert paired_scores.shape == (n, n)
    assert sources.shape == offset.shape == classes.shape == (n,)
    diagonal = paired_scores.diagonal()
    sums, counts = [], []
    for i in range(0, n, batch):
        sl = slice(i, i+batch)
        a = diagonal[sl, None] - paired_scores[sl]
        b = diagonal[None] - paired_scores[:, sl].T
        shift = offset[sl, None] - offset[None]
        same = classes[sl, None] == classes[None]
        different = sources[sl, None] != sources[None]
        masks = torch.stack((same & different, ~same & different), 1).float()
        values = measures(a, b, shift)
        rows = [torch.stack([(value * masks[:, j]).sum(1, dtype=torch.float64)
                             for j in range(2)], 1) for value in values]
        sums.append(torch.stack(rows, 2))
        counts.append(masks.sum(-1))
    sums = torch.cat(sums)
    counts = torch.cat(counts)
    assert (counts > 0).all()
    return sums / counts[..., None], counts


def residual_readout(states, gain, bias, proj, eps):
    """Additive contributions to the deployed unit vector, at its actual two denominators."""
    x = torch.cat((states[:, :1], states[:, 1:] - states[:, :-1]), dim=1)
    centered = x - x.mean(2, keepdim=True)
    last = states[:, -1]
    sd = (last.var(1, keepdim=True, unbiased=False) + eps).sqrt()
    terms = (centered * gain) @ proj / sd[:, :, None]
    terms = torch.cat((terms, (bias @ proj).expand(len(x), 1, -1)), 1)
    y = ((last - last.mean(1, keepdim=True)) / sd * gain + bias) @ proj
    return terms / y.norm(dim=-1)[:, None, None]
