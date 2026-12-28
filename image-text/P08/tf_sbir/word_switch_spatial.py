"""Fix endpoint logits and the spatial profiles derived from the two endpoints."""

import torch
from torch.nn import functional as F

from tf_sbir import word_switch_plane as plane


MAPS = ("direction", "plane", "outside", "profile", "spatial_rest", "induced",
        "free", "fixed", "reversed")
FIELDS = ("before", "after", "outside_length", "profile_length", "free_length", "switched")
RANKS = plane.RANKS
PAIRS = ("self", "other", "margin", "win", "different", "count")
EFFECTS = ("outside", "spatial_rest", "free")


def orthogonal(x):
    q, r = torch.linalg.qr(x, mode="reduced")
    assert r.diagonal(dim1=-2, dim2=-1).abs().min()>1e-12
    return q


def project(x, q):
    return q@(q.transpose(-1, -2)@x)


def isolate(residual, weight, axes):
    """Two projections in different spaces. The hidden reflection also preserves patch norms."""
    coeff = residual@axes.transpose(1, 2)
    probes = torch.cat((torch.ones_like(weight[:, :, None]), weight[:, :, None], coeff), 2)
    loc = orthogonal(probes)
    # E.T times ones is zero. Three additional hidden directions suffice.
    moments = residual.transpose(1, 2)@probes[:, :, 1:]
    hidden = orthogonal(torch.cat((axes.transpose(1, 2), moments), 2))
    plane = coeff@axes
    outside = residual-plane
    spatial = project(outside, loc)
    fixed = project(residual.transpose(1, 2), hidden).transpose(1, 2)
    free = residual-fixed
    return plane, outside, spatial, free, loc, hidden


def contrast(u0, u1, du, words):
    z0, z1 = (100*(v@words.T) for v in (u0, u1))
    a = z1.argmax(1)
    b = z0.scatter(1, a[:, None], -torch.inf).argmax(1)
    choices = torch.stack((a, b), 1)
    u0, u1, du = u0.double(), u1.double(), du.double()
    w = 100*(words[a].double()-words[b].double())
    weight = F.normalize(du.norm(dim=2), p=1, dim=1)
    residual = du-weight[:, :, None]*du.sum(1, keepdim=True)
    axes = plane.basis(u0, u1)
    base, outside, spatial, free, loc, hidden = isolate(residual, weight, axes)
    # Reflect every patch by the same matrix 2QQ' - I in the output space.
    rotated = 2*project(du.transpose(1, 2), hidden).transpose(1, 2)-du
    changed = rotated-weight[:, :, None]*rotated.sum(1, keepdim=True)
    points = torch.stack((u0, u1), 2)
    errors = torch.stack(((rotated@rotated.transpose(1, 2)-du@du.transpose(1, 2)).abs().max(),
                          (words.double()@(project(points, hidden)-points)).abs().max()*200,
                          (changed-residual+2*free).abs().max(),
                          (rotated.sum(1)-du.sum(1)).abs().max(),
                          (loc.transpose(1, 2)@free).abs().max(),
                          (free@axes.transpose(1, 2)).abs().max()))
    spatial_rest = outside-spatial
    def read(x):
        return (x@w.unsqueeze(2))[:, :, 0]
    maps = torch.stack([read(x) for x in (residual, base, outside, spatial,
                        spatial_rest, spatial_rest-free, free, residual-free, changed)], 1)
    stats = torch.stack(((u0*w).sum(1), (u1*w).sum(1), maps[:, 2].norm(dim=1),
                         maps[:, 3].norm(dim=1), maps[:, 6].norm(dim=1),
                         (z0.argmax(1)!=a).double()), 1)
    # E suffices to reconstruct all three matrix residuals for the post-score comparison.
    return maps, stats, choices, errors, residual.float(), weight.float(), axes.float()


def match(x, directions, src, ids):
    """Post-score pairing within a class, and within the same switch status."""
    y = x@directions.T
    valid = src[:, None]!=src
    n = valid.sum(1)
    assert n.min()>0
    own = y.diagonal()
    paired = (own[:, None]+own[None]-y-y.T)/2
    agree = .5+.5*paired.masked_fill(paired.abs()<1e-10, 0).sign()
    changed = (ids[:, None]!=ids[None]).any(2)
    def avg(z):
        return (z*valid).sum(1)/n
    return torch.stack((own, avg(y), avg(paired), avg(agree), avg(changed.double()), n.double()), 1)
