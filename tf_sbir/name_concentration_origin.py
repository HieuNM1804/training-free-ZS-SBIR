"""Ordered-logit counterfactuals for concentration only. No retrieval score uses these pairs."""

import torch

from tf_sbir.name_selection_audit import donors


FACTORS = ("spread", "gap", "rest")
METRICS = ("root_affinity", "win")
PAIRS = ("native", "drawing_prompt", "photo_prompt", "crossed", "locked")
GROUPS = ("all", "different", "redraw", "self")


def split(logits):
    """Represent each sorted input by three factors, discarding its softmax offset."""
    z = logits.double().sort(dim=1, descending=True).values
    rest = z[:, 1:]-z[:, 1:2]
    scale = rest.std(1, correction=0, keepdim=True)
    if not (scale>0).all():
        raise ValueError("The tail must have a nonzero standard deviation")
    return z.std(1, correction=0, keepdim=True), (z[:, :1]-z[:, 1:2])/scale, rest/scale


def affinity(spread, gap, rest):
    z = torch.cat((gap, rest), dim=1)
    p = (z*(spread/z.std(1, correction=0, keepdim=True))).softmax(1)
    return p.sqrt().sum(1)/z.shape[1]**.5


def separate(a, b):
    """Return one half of the signed win effect, and the full cardinal difference."""
    values = torch.stack([affinity(*[a[j] if mask&(1<<j) else b[j] for j in range(3)])
                          for mask in range(8)], 1)
    diff = values-values.flip(1)
    # Round-off in log, sort and reconstruction should not create a winner for tied rows.
    sign = diff.sign().masked_fill(diff.abs()<1e-13, 0.)
    game = torch.stack((diff/2, sign/4), 2)
    pieces = []
    for j in range(3):
        other = 7-(1<<j)
        first = game[:, 1<<j]-game[:, 0]
        last = game[:, 7]-game[:, other]
        middle = sum(game[:, (1<<k)|(1<<j)]-game[:, 1<<k] for k in range(3) if k!=j)
        pieces.append((first+last)/3+middle/6)
    result = torch.stack(pieces, dim=-1)
    delta = game[:, 7]-game[:, 0]
    assert (result.sum(-1)-delta).abs().max()<1e-12
    return torch.cat((delta[..., None], result), dim=2)


def study_pair(first, second):
    a, b = split(first), split(second)
    effects = separate(a, b)
    summaries = []
    for z, codes in ((first, a), (second, b)):
        raw = z.double().softmax(1).sqrt().sum(1)/z.shape[1]**.5
        reconstructed = affinity(*codes)
        assert (raw-reconstructed).abs().max()<1e-12
        summaries.append(torch.stack((raw, codes[0][:, 0], codes[1][:, 0]), 1))
    return effects, torch.stack(summaries, 1)


def opponents(base, source, k):
    """Opponent weights for every original gallery row of one class."""
    main, tail, factor = donors(base, source, k)
    same = source[:, None]==source[None]
    eyes = torch.eye(len(source), device=base.device, dtype=torch.bool)
    redraw = same & ~eyes
    def average(mask):
        p = mask.double()/mask.sum(1, keepdim=True).clamp_min(1)
        return p@main+(p*factor.T)@tail
    self_weight = main+factor.diagonal()[:, None]*tail
    weights = torch.stack((torch.ones_like(main), average(~same), average(redraw), self_weight), dim=1)
    weights.scatter_(2, source[:, None, None].expand(-1, len(GROUPS), 1), 0.)
    valid = redraw.any(1)
    count = weights.sum(2)
    assert (count[valid, 1:]-k).abs().max()<1e-8 and (count[:, 0]==base.shape[1]-1).all()
    return weights/count.clamp_min(1)[..., None], valid


def local(base, source, photo_logits, k):
    """Compute the eight counterfactuals once per distinct source index and photo row."""
    codes = split(photo_logits)
    mass, ok = opponents(base, source, k)
    # Only memoize repeated references to the same row. Keep each drawing and gallery index.
    references, mapping = source.unique(return_inverse=True)
    d = len(photo_logits)
    all_rows = torch.arange(d, device=source.device)
    left, right = torch.cartesian_prod(references, all_rows).T
    parts = []
    for i, j in zip(left.split(2048), right.split(2048), strict=True):
        parts.append(separate([z[i] for z in codes], [z[j] for z in codes]))
    values = torch.cat(parts).view(len(references), d, 8)
    result = (mass@values[mapping]).reshape(len(source), len(GROUPS), 2, 4)
    return result, ok
