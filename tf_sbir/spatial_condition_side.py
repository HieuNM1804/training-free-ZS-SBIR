"""Which word distribution can actually change when a shared spatial bit is observed?"""

import math

import torch


KEYS = ("own", "joint", "photo", "sketch", "opposite", "shuffled")
FIELDS = ("peak", "diversity", "observation", "change", "bound", "absolute", "tv", "collision")
ARMS = ("photo", "sketch")


def posterior(q, y, probability):
    """Rows q and y may broadcast over pairs. Return the agreement after updating q."""
    likelihood = q*probability
    z = likelihood.sum(-1)
    return (likelihood*y).sum(-1)/z.clamp_min(1e-30), z


def scores(sketch, photo, geom, factor, wrong):
    q, y, c = sketch[None], photo[:, None, :], factor/2
    prior = sketch@photo.T
    post, z = posterior(q, y, c)
    old, u = posterior(y, q, c)
    opposite, b = posterior(q, y, 1-c)
    shuffled, _ = posterior(q, y, c[:, :, wrong])
    table = dict(own=prior, joint=(2*z*post).T, photo=old.T,
                 sketch=post.T, opposite=opposite.T, shuffled=shuffled.T)
    err = torch.stack(((post*z-old*u).abs().max(), (b+z-1).abs().max(),
                       (post*z+opposite*b-prior.T).abs().max()))
    return {k: v*geom for k, v in table.items()}, err, torch.stack((z.min(), u.min(), b.min()))


def measure(q, y, c, radius):
    """Exact single-pair audit, double precision. Bound the effect using observable geometry."""
    q, y = [v.double()/v.double().sum(1, keepdim=True) for v in (q, y)]
    c = c.double()
    before = (q*y).sum(1)
    post, z = posterior(q, y, c)
    shift = post-before
    cov = (q*(y-before[:, None])*(c-z[:, None])).sum(1)
    gini = 1-q.square().sum(1)
    span = y.amax(1)-y.amin(1)
    angle = radius.double().clamp(0, 1).asin()/math.pi
    bound = span*gini*angle/z
    tv = .5*(q*(c/z[:, None]-1)).abs().sum(1)
    assert (shift-cov/z).abs().max()<1e-10
    assert ((c-.5).abs().amax(1)-angle).max()<1e-5
    assert (shift.abs()-span*tv).max()<1e-9
    assert (span*tv-bound).max()<1e-5
    return torch.stack((q.amax(1), gini, z, shift, bound, shift.abs(), tv, before), 1)
