"""Conditional word agreement and matching diagnostics for frozen ranked pairs."""

import torch

FIELDS = ("residual", "chance", "excess", "ceiling", "whole", "posterior", "photo_mass")
STRATA = ("head", "same_score", "same_posterior", "same_photo", "source", "same_word_source")


def terms(query, photos):
    """Hold out the largest lexical contribution for each pair. Last axis is nouns.

    A tie is broken by the original vocabulary order. Explicitly zero the chosen
    entry before summing, since floating point probabilities can round to one.
    """
    p, y = torch.broadcast_tensors(query.double(), photos.double())
    mass = p*y
    index = mass.argmax(-1, keepdim=True)
    def without(x):
        return x.scatter(-1, index, 0.)
    def chosen(x):
        return x.gather(-1, index).squeeze(-1)
    def root(x):
        return (x / x.sum(-1, keepdim=True)).sqrt()
    a, b = root(without(p)), root(without(y))
    observed = (a*b).sum(-1)
    expected = a.sum(-1)*b.sum(-1)/(p.shape[-1]-1)
    upper = (a.sort(-1).values*b.sort(-1).values).sum(-1)
    whole = (root(p)*root(y)).sum(-1)
    rm = without(mass).sum(-1)
    rp = without(y).sum(-1)
    odds = chosen(mass).log()-rm.log()
    photo = chosen(y).log()-rp.log()
    values = torch.stack((observed, expected, observed-expected, upper, whole,
                          odds.sigmoid(), photo.sigmoid()), dim=-1)
    return index.squeeze(-1), odds, photo, values


def mean(x, valid):
    total = (x*valid[..., None]).sum(1)
    return total/valid.sum(1, keepdim=True).clamp_min(1)


def bracket(x, y, value, other, same):
    """Compare a positive row with bracketing negatives at its covariate.

    Only rows sharing the query and dominant word are eligible. Average exact
    ties across ALL negatives, including duplicate gallery rows. No extrapolation.
    """
    delta = y[:, None, :]-x[:, :, None]
    lo = delta.masked_fill(~same | (delta>0), -torch.inf).amax(-1)
    hi = delta.masked_fill(~same | (delta<0), torch.inf).amin(-1)
    keep = lo.isfinite() & hi.isfinite()
    def average_at(z):
        w = (same & (delta == z[..., None])).to(other.dtype)
        return (w@other)/w.sum(-1, keepdim=True).clamp_min(1)
    distance = (hi-lo).masked_fill(~keep, 0.)
    t = -lo.masked_fill(~keep, 0.)/torch.where(distance>0, distance, 1.)
    estimated = torch.lerp(average_at(lo), average_at(hi), t[..., None])
    return keep, value-estimated, distance


def audit(score, p, y, labels, gallery, source, k):
    """Labels and source IDs are used only here, after computing the entire score."""
    positive = labels[:, None] == gallery[None]
    batch = len(p)
    row = torch.arange(batch, device=p.device)
    assert positive[row, source].all()
    def top(mask, n):
        return score.masked_fill(~mask, -torch.inf).topk(n, dim=1).indices
    # Include every same-class photo for the source test. Only the first k
    # of these positives enter the hard-negative comparisons.
    a = top(positive, max(k, int(positive.sum(1).max())))
    b = top(~positive, k)
    assert not positive.gather(1, b).any()
    left = positive.gather(1, a)
    av = [terms(p[:, None], y[chunk]) for chunk in a.split(k, dim=1)]
    wa, oa, pa, va = [torch.cat(items, 1) for items in zip(*av)]
    wb, ob, pb, vb = terms(p[:, None], y[b])
    rows = []
    def add(valid, gap, span=None):
        count = valid.sum(1, keepdim=True)
        width = mean(span[..., None], valid) if span is not None else torch.zeros_like(count)
        rows.append(torch.cat((count, width, mean(gap, valid)), dim=1))
    use = left[:, :k]
    add(use, va[:, :k]-vb.mean(1, keepdim=True))
    same = use[..., None] & (wa[:, :k, None]==wb[:, None])
    for x, z in ((score.double().gather(1, a), score.double().gather(1, b)), (oa, ob), (pa, pb)):
        add(*bracket(x[:, :k], z, va[:, :k], vb, same))
    exact = a==source[:, None]
    assert (exact.sum(1)==1).all()
    src = exact.long().argmax(1)
    others = left & ~exact
    diff = va[row, src][:, None]-va
    add(others, diff)
    add(others & (wa == wa[row, src][:, None]), diff)
    output = torch.stack(rows, dim=1)
    assert output.isfinite().all() and (output[:, :, 1]>=0.).all()
    return output
