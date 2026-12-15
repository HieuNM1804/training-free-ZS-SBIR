"""Within-class source exchanges after scoring. No alternate rankings for deployment."""

import torch
from torch.nn import functional as F

STRATA = ("four", "query")
FIELDS = ("locked", "collision", "whole", "without", "residual", "chance",
          "excess", "text_plane", "outside")
METRICS = ("gap", "assign", "one", "both", "reverse", "shared", "tie")


def planes(draw, photo):
    """Two conditional prompt directions per shared noun, in the remaining vocabulary.

    The leading noun and the constant direction have zero weight on each axis.
    The order of the two prompts does not change the projector.
    """
    def gram(words):
        a = words.double()
        a = a-a.mean(0)
        gram = a@a.T
        gram.fill_diagonal_(0.)
        gram = gram - gram.sum(1, keepdim=True)/(len(a)-1)
        gram.fill_diagonal_(0.)
        return gram
    first, second = map(gram, (draw, photo))
    a = F.normalize(first)
    b = F.normalize(second - (a*second).sum(1, keepdim=True)*a)
    frame = torch.stack((a, b), dim=1)
    assert (frame@frame.transpose(1, 2)-torch.eye(2, device=a.device)).abs().max()<1e-9
    assert frame.sum(2).abs().max()<1e-9
    return frame


def dominant(p, y):
    return torch.cat([(part[:, None]*y[None]).argmax(2) for part in p.split(16)])


def block(p, y, score, frame, i, j, w):
    """Hold the same w out of both the diagonal and off-diagonal entries."""
    a, b = torch.stack((p[i], p[j]), 1), torch.stack((y[i], y[j]), 1)
    def dot(x, z):
        return torch.stack(((x*z).sum(2), (x*z.flip(1)).sum(2)), 2)
    def remove(x):
        return x.scatter(2, w[:, None, None].expand(-1, 2, 1), 0.)
    def line(x, z):
        return torch.stack((x*z, x*z.flip(1)), 2)
    def unit(x):
        return x/x.norm(dim=2, keepdim=True)
    locked = torch.stack((torch.stack((score[i, i], score[j, j]), 1),
                          torch.stack((score[i, j], score[j, i]), 1)), 2)
    collision, whole = dot(a, b), dot(a.sqrt(), b.sqrt())
    x0, z0 = remove(a.sqrt()), remove(b.sqrt())
    x, z = unit(x0), unit(z0)
    residual = dot(x, z)
    chance = line(x.sum(2), z.sum(2))/(p.shape[1]-1)
    def coords(v):
        return (v[:, :, None]*frame[w][:, None]).sum(-1)
    text = dot(coords(x), coords(z))
    outside = residual-chance-text
    return torch.stack((locked, collision, whole, dot(x0, z0), residual, chance,
                        residual-chance, text, outside), 3)


def measures(table):
    # Index 1 is sketch, index 2 is correct or crossed photo.
    margin = table[:, :, 0]-table[:, :, 1]
    gap = margin.mean(1)
    def wins(x):
        return (x.sign()+1)/2
    single = wins(margin)
    both, reverse = single.prod(1), (1-single).prod(1)
    return torch.stack((gap, wins(gap), single.mean(1), both, reverse,
                        1-both-reverse, (gap==0).double()), 2)


def analyze(p, y, score, source, outside_pilot, frame):
    """One class at a time, source photos in sketch order. Count both directions."""
    p, y = [F.normalize(t.double(), p=1) for t in (p, y)]
    d = dominant(p, y)
    w, u = d.diagonal(), p.argmax(1)
    four = (w[:, None]==w[None]) & (d==w[:, None]) & (d.T==w[:, None])
    query = u[:, None]==u[None]
    available = (source[:, None]!=source[None]).triu(1)
    panels = torch.stack((torch.ones_like(available), outside_pilot[:, None] & outside_pilot[None]))
    counts = 2*(panels & available).sum((1, 2))
    keys = []
    for mask, terms in ((four, w), (query, u)):
        i, j = (available & mask).nonzero(as_tuple=True)
        selected = panels[:, i, j].double()
        sums = score.new_zeros(2, len(FIELDS), len(METRICS), dtype=torch.double)
        for k in range(0, len(i), 4096):
            sl = slice(k, k+4096)
            values = block(p, y, score, frame, i[sl], j[sl], terms[i[sl]])
            report = measures(values)
            sums += (selected[:, sl]@report.flatten(1)).reshape_as(sums)
        keys.append(torch.cat((2*selected.sum(1, keepdim=True), 2*sums.flatten(1)), 1))
    result = torch.stack(keys, 1)
    assert torch.isfinite(result).all()
    return counts, result
