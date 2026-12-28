"""Analytic cross-products over all distinct human redraws of the same photo."""

import torch


NAMES = ("contrast", "contrast_squared", "contrast_repeat", "preference_squared",
         "preference_repeat", "redraw_variance", "common_shift_preference", "common_shift_square")


def per_source(x, ids, count):
    sums = torch.zeros((len(count), x.shape[1]), dtype=x.dtype, device=x.device)
    return sums.index_add_(0, ids, x) / count[:, None]


def terms(a, b, photo, shift, indices, counts):
    """Moments for each ordered pair of sources, containing all their original sketches.

    a is the single-query margin over each of the matched photos. b is
    the contribution to a from a single query component. photo is the
    corresponding contribution of the matched photo in the query slot.
    """
    a_bar = per_source(a, indices, counts)
    b_bar = per_source(b, indices, counts)
    prod = per_source(a*b, indices, counts)
    # E[x_r y_s], ordered distinct drawings, excluding only the same row.
    cross = (counts[:, None]*a_bar*b_bar - prod)/(counts[:, None]-1)
    mixed = a_bar*b_bar.T
    symmetric = lambda z: .25 * (z + z.T)
    repeat = symmetric(cross + mixed)
    noise = symmetric(prod - cross)
    # The preference term uses half the sum of the two query displacements
    # from their respective photos. Unit photos make its total identical to D.
    m = .5 * (a_bar - a_bar.T)
    pref = symmetric(cross - mixed) - .5*(photo-photo.T)*m
    return (.5*(b_bar+b_bar.T), repeat+noise, repeat, pref+noise, pref, noise,
            shift*m, shift.square())


def margins(x, gallery, src):
    scores = x @ gallery.T
    return scores.gather(1, src[:, None]) - scores


def contributions(q, g, src, labels, pieces):
    """Keep only repeated-source pairs for the repeatability diagnostic, never for ranking."""
    ids, inverse, count = torch.unique(src, sorted=True, return_inverse=True, return_counts=True)
    keep = count > 1
    eligible = keep[inverse]
    ids, inverse, count = torch.unique(src[eligible], sorted=True, return_inverse=True, return_counts=True)
    assert (count > 1).all()
    q0, g0 = q[eligible], g[ids]
    a = margins(q0, g0, inverse).double()
    cats = labels[ids]
    same = cats[:, None] == cats[None]
    classes = cats.unique(sorted=True)
    owner = (classes[:, None] == cats[None]).double()
    weight = (count[:, None] * count[None, :]).double()
    weight.fill_diagonal_(0)
    weights = [weight*same, weight*~same]
    sizes = torch.stack([owner @ m.sum(1) for m in weights], 1)
    assert (sizes > 0).all()
    grid = torch.arange(len(ids), device=g.device)

    def summarize(query, gallery):
        x, y = query[eligible], gallery[ids]
        b = margins(x, g0, inverse).double()
        p = margins(y, g0, grid).double()
        t = (g0 @ (x-y[inverse]).mean(0)).double()
        out = terms(a, b, p, t[:, None]-t[None], inverse, count)
        result = []
        for mask in weights:
            sums = torch.stack([(u * mask).sum(1) for u in out], dim=1)
            result.append(owner @ sums)
        return torch.stack(result, 1) / sizes[:, :, None]

    reports = {"total": summarize(q, g)}
    for name, (x, y) in pieces.items():
        reports[name] = summarize(x, y)
    return reports, sizes, eligible
