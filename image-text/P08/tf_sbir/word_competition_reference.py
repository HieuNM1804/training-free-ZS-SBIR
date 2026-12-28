"""Which words reverse the geometry of a fixed reference bank? No gallery or labels."""

import torch


def exposure(p, y, geometry, tile=1024):
    """Reference pairs (i,j) with G_j > G_i > 0 but S_i > S_j.

    Attribute the reversal to the leading word of i only when removing it
    from BOTH scores gives S'_i < S'_j. The remaining mass abstains.
    """
    if p.ndim != 2 or y.ndim != 2 or p.size(1) != y.size(1):
        raise ValueError("Expected two matrices over the same words")
    if geometry.shape != (len(p), len(y)) or tile <= 0:
        raise ValueError("Expected one geometry score per sketch and anchor")
    # Float64 for the leave-one-out difference and for duplicate anchors.
    p, y, g = p.double(), y.double(), geometry.double()
    text = y.T.contiguous()
    contributions = p[:, None] * y[None]
    leading, word = contributions.max(-1)
    score = g * contributions.sum(-1)
    chosen = p.gather(1, word)
    del contributions
    total = {k: torch.zeros_like(p, dtype=torch.int64)
             for k in ("reverse", "pivotal", "agree", "confirm", "frequency")}
    total["frequency"].scatter_add_(1, word, (g > 0).long())
    for i in range(0, len(y), tile):
        sl = slice(i, i + tile)
        win = (score[:, sl, None] > score[:, None]) & (g[:, sl, None] > 0) & (g[:, None] > 0)
        up = win & (g[:, sl, None] < g[:, None])
        down = win & (g[:, sl, None] > g[:, None])
        del win
        removed = score[:, sl] - g[:, sl] * leading[:, sl]
        rival = score[:, None] - g[:, None] * (chosen[:, sl, None] * text[word[:, sl]])
        flips = removed[:, :, None] < rival
        del rival
        for k, mask in (("reverse", up), ("pivotal", up & flips),
                        ("agree", down), ("confirm", down & flips)):
            total[k].scatter_add_(1, word[:, sl], mask.sum(-1))

    def share(name, base):
        return total[name].double() / total[base].sum(1, keepdim=True).clamp_min(1)

    risks = dict(pivotal=share("pivotal", "reverse"), reverse=share("reverse", "reverse"),
                 confirm=share("confirm", "agree"), frequency=share("frequency", "frequency"))
    return risks, {k: v.sum(1) for k, v in total.items()}


def expectation(p, risk):
    """Expected unnormalized word weights after one deletion or abstention."""
    return (p.double() * (1 - risk)).to(p.dtype)
