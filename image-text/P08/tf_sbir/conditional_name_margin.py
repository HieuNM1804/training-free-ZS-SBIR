"""Post-score decomposition of the conditional context effect on source wins."""

import torch

STRATA = ("same", "source_weighted", "strongest")
FIELDS = ("whole", "context", "base", "updated", "word", "word_update", "geometry",
          "geometry_update", "favorable", "adverse", "rescued", "lost", "both_positive",
          "same_sign", "same_adjust", "mean_context_delta", "roundoff")


def win(delta):
    return (delta.sign()+1)/2


def margins(base, context, new, whole, word, geometry, src):
    """Per-competitor values for all photos. Source column masked only by the caller."""
    def own(x):
        return x.gather(1, src[:, None])
    def delta(x):
        return own(x)-x
    def result(x):
        return win(delta(x))
    adjusted = base*(1+context)
    ratio = 1+(own(context)+context)/2
    shift = (own(base)+base)*delta(context)/2
    change = delta(adjusted)
    error = (delta(base)*ratio+shift-change).abs().max()
    assert error<1e-12 and (ratio>0).all()
    correct, final = result(base), result(new)
    positive = (base>0)&(own(base)>0)
    agree = win(shift)
    favorable, adverse = (1-correct)*agree, correct*(1-agree)
    diff = final-correct
    same = (base.sign()==own(base).sign())
    return torch.stack((result(whole), result(context), correct, final, result(word),
                        result(word*(1+context)), result(geometry), result(geometry*(1+context)),
                        favorable, adverse, diff.clamp_min(0.), (-diff).clamp_min(0.),
                        positive.double(), same.double(), agree, delta(context),
                        (final-result(adjusted)).abs()), dim=-1), error


def audit(base, context, new, whole, word, geometry, source, multiplicity, labels, gallery, k):
    data, err = margins(base.double(), context.double(), new.double(), whole.double(),
                        word.double(), geometry.double(), source)
    assert data.isfinite().all()
    use = (labels[:, None]==gallery[None]).scatter(1, source[:, None], False)
    # Membership frozen at the pre-intervention score.
    ids = base.masked_fill(~use, -torch.inf).topk(k, dim=1).indices
    head = use & torch.zeros_like(use).scatter_(1, ids, True)
    weights = torch.stack((use.double(), use*multiplicity[None].double(), head.double()), 1)
    counts = weights.sum(-1, keepdim=True)
    assert (counts>0).all()
    return torch.cat((counts, (weights@data)/counts), dim=2), err
