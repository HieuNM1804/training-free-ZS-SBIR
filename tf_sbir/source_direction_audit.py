"""Symmetric and directional contributions to opponent-selection contrasts."""

import torch

from tf_sbir.name_selection_audit import donors, METHODS, GROUPS

WEIGHTS = ("drawing", "source")
COLUMNS = ("direct", "balanced", "direction", "assignment", "both", "reverse", "shared")


def membership(base, source, k):
    """Unnormalized inclusion probability for each ordered pair of distinct sources.

    A donor selects k candidates from the class excluding only the target source.
    Index output columns by opponent drawing after taking membership probabilities
    over the full gallery of this class (including non-source and repeated photos).
    """
    main, tail, factor = donors(base, source, k)
    n = len(source)
    same = source[:, None]==source[None]
    in_class = (~same).double()
    eye = torch.eye(n, device=base.device, dtype=torch.double)
    redraw = same.double()-eye
    ok = (redraw.sum(1)>0)&(in_class.sum(1)>0)
    def mean(donor):
        w = donor/donor.sum(1, keepdim=True).clamp_min(1)
        return w@main+(w*factor.T)@tail
    self_weight = main+factor.diagonal()[:, None]*tail
    layers = (torch.ones_like(main), mean(in_class), mean(redraw), self_weight)
    valid = (~same) & ok[:, None] & ok[None]
    result = torch.stack([x[:, source]*valid for x in layers], dim=0)
    assert result.min()>=0 and result.max()<=1+1e-10
    return result, ok


def contributions(scores, source, masks):
    table = scores[:, source]
    gap = table.diagonal()[:, None]-table
    win = (1+gap.sign().double())/2
    both = win*win.T
    reverse = (1-win)*(1-win.T)
    shared = 1-both-reverse
    middle = (win+win.T)/2
    skew = (win-win.T)/2
    assignment = (1+(gap.double()+gap.T.double()).sign())/2
    values = torch.stack((win, middle, skew, assignment, both, reverse, shared))
    return (masks.flatten(2)@values.flatten(1).T)


def measure(base, tables, source, k):
    selected, valid = membership(base, source, k)
    size = torch.bincount(source)[source].double()
    weights = torch.stack((selected, selected/size[:, None]/size[None, :]))
    count = weights.sum((2, 3))
    sums = torch.stack([contributions(x, source, weights) for x in tables], dim=2)
    assert (count>0).all() and sums.isfinite().all()
    # The uniform baseline uses only photo order. Paired balance forces 50%.
    assert (sums[:, :, METHODS.index("uniform"), 1]-.5*count).abs().max()<1e-7
    assert (sums[..., 0]-sums[..., 1]-sums[..., 2]).abs().max()<1e-7
    return count, sums, valid
