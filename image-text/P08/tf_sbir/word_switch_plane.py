"""What is left of a spatial word contrast if all endpoint logits and norms are fixed?"""

import torch
from torch.nn import functional as F

from tf_sbir import sketched_word_switch as switch


MAPS = ("direction", "chord", "bisector", "plane", "outside", "reflected", "advance",
        "midpoint", "magnitude", "raw")
RANKS = ("within_rank", "global_rank", "source", "mean_other")
FIELDS = ("before", "after", "angle", "outside_ratio", "outside_length", "path_length")


def unit(x):
    return F.normalize(x-x.mean(-1, keepdim=True), dim=-1)


def basis(u0, u1):
    d = F.normalize(u1-u0)
    v = u1+u0
    m = F.normalize(v-d*(v*d).sum(1, keepdim=True))
    axes = torch.stack((d, m), dim=1)
    err = (axes@axes.transpose(1, 2)-torch.eye(2, device=d.device, dtype=d.dtype)).abs().max()
    assert err<1e-8
    return axes


def turn(x, axes):
    """Angle pi on the orthogonal complement of both endpoints."""
    return 2*((x@axes.transpose(1, 2))@axes)-x


def contrast(u0, u1, du, words):
    z0, z1 = (100*(v@words.T) for v in (u0, u1))
    a = z1.argmax(1)
    b = z0.scatter(1, a[:, None], -torch.inf).argmax(1)
    choices = torch.stack((a, b), 1)
    # Work in double precision after selecting the exact same CLIP decisions.
    u0, u1, du = u0.double(), u1.double(), du.double()
    norm = du.norm(dim=2)
    weight = F.normalize(norm, p=1, dim=1)
    residual = du-weight[:, :, None]*du.sum(1, keepdim=True)
    axes = basis(u0, u1)
    c = 100*(words[a].double()-words[b].double())
    coord = residual@axes.transpose(1, 2)
    parts = coord*(axes@c.unsqueeze(2)).transpose(1, 2)
    chord, bisector = parts.unbind(2)
    plane = chord+bisector
    raw = (du@c.unsqueeze(2))[:, :, 0]
    actual = (residual@c.unsqueeze(2))[:, :, 0]
    outside = actual-plane
    rotated = turn(du, axes)
    reflected = turn(residual, axes)
    changed = (reflected@c.unsqueeze(2))[:, :, 0]
    endpoints = torch.stack((u0, u1), 1)
    logits = endpoints@words.double().T
    errors = torch.stack(((rotated@rotated.transpose(1, 2)-du@du.transpose(1, 2)).abs().max(),
                          (turn(endpoints, axes)@words.double().T-logits).abs().max()*100,
                          (changed-(plane-outside)).abs().max(),
                          (rotated.sum(1)-du.sum(1)).abs().max(),
                          (residual.sum(1)).abs().max()))
    stats = torch.stack(((u0*c).sum(1), (u1*c).sum(1), (u0*u1).sum(1).clamp(-1, 1).acos(),
                         outside.norm(dim=1)/actual.norm(dim=1).clamp_min(1e-15),
                         outside.norm(dim=1), (u1-u0).norm(dim=1)), 1)
    maps = torch.stack((actual, chord, bisector, plane, outside, changed, coord[:, :, 0],
                        coord[:, :, 1], weight, raw), dim=1)
    return maps, stats, choices, errors
