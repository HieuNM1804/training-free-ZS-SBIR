"""Conditional agreement over a shared noun and a random spatial hyperplane."""

import math

import torch
from torch.nn import functional as F

from tf_sbir import word_switch_plane as plane


VARIANTS = ("base", "own", "shared", "profile", "outside", "magnitude", "advance", "wrong_word")
ARMS = ("native", "locked")
KEYS = tuple(f"{arm}_{key}" for arm in ARMS for key in VARIANTS)


def projected(u0, u1, delta, words, keep_full=False):
    """Three image-specific spatial coordinates for every word.

    The column span is independent of text. Each word is contrasted against
    the same pre-message distribution, including all its alternative names.
    """
    prior = (100*(u0.double()@words.double().T)).softmax(1)
    # Subtract the leading vector before the expectation. Otherwise near-unit
    # probability can destroy the tiny difference needed for its own map.
    contrast = words.double()[None]-words.double()[prior.argmax(1)][:, None]
    contrast = contrast-(prior[:, None, :]@contrast)
    contrast = F.normalize(contrast, dim=2, eps=1e-100)
    weight = F.normalize(delta.double().norm(dim=2), p=1, dim=1)
    e = delta.double()-weight[:, :, None]*delta.double().sum(1, keepdim=True)
    axis = plane.basis(u0.double(), u1.double())
    coord = e@axis.transpose(1, 2)
    outside = e-coord@axis
    magnitude = weight-weight.mean(1, keepdim=True)
    probes = torch.cat((magnitude[:, :, None], coord), 2)
    probes = probes-probes.mean(1, keepdim=True)
    basis, r = torch.linalg.qr(probes, mode="reduced")
    if r.diagonal(dim1=1, dim2=2).abs().min()<1e-10:
        # The full projector is still defined if a spatial probe is redundant.
        left, values, _ = torch.linalg.svd(probes, full_matrices=False)
        basis = left*(values>1e-10)[:, None, :]
    projected = basis.transpose(1, 2)@outside
    def codes(matrix):
        return F.normalize(matrix.float()@contrast.transpose(1, 2).float(), dim=1)
    info = dict(basis=basis.float(), profile=codes(projected),
                magnitude=F.normalize(magnitude.float(), dim=1),
                advance=F.normalize(coord[:, :, 0].float(), dim=1))
    if keep_full:
        info["outside"] = codes(outside)
    return info


def agreement(cosine):
    """Twice the collision probability. A zero map contributes the independent value."""
    return 1+(2/math.pi)*torch.asin(cosine.clamp(-1., 1.))


def spatial(sketch, data):
    coords = sketch@data["basis"]
    x = coords@data["profile"]
    y = sketch@data["outside"]
    return (agreement(x), agreement(y), agreement(sketch@data["magnitude"].T),
            agreement(sketch@data["advance"].T))


def scores(query, photo, base, spatial_codes, wrong):
    """Use all 601 words. Average exactly over the spatial hyperplane and the word.

    profile and outside have shape [photos, sketches, words]. Shared uses the
    photo's own spatial response marginalized over its words before seeing the query.
    """
    profile, outside, magnitude, advance = spatial_codes
    own = (query@photo.T)*base
    def weighted(table):
        return (table*(query[None]*photo[:, None, :])).sum(-1).T*base
    shared = (profile@photo[:, :, None])[:, :, 0].T
    return dict(base=base, own=own, shared=own*shared, profile=weighted(profile),
                outside=weighted(outside), magnitude=own*magnitude, advance=own*advance,
                wrong_word=weighted(profile[:, :, wrong]))
