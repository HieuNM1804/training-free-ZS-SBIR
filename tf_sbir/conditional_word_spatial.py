"""Condition on spatial agreement instead of rewarding any coincident layout."""

import torch

from tf_sbir import word_spatial_agreement as original


ARMS = original.ARMS
VARIANTS = ("base", "own", "shared", "joint", "conditional", "opposite", "outside", "wrong_word")
KEYS = tuple(f"{arm}_{key}" for arm in ARMS for key in VARIANTS)
projected = original.projected
spatial = original.spatial


def condition(query, photo, factor):
    """Return the marginal, joint and conditional probabilities.

    factor is twice the Bernoulli likelihood given each word.
    With an impossible observation, retain the prior over words.
    """
    weights = photo[:, None, :]*(.5*factor)
    marginal = weights.sum(2)
    numerator = (weights*query[None]).sum(2)
    denominator = torch.where(marginal>0, marginal, 1.)
    prior = photo@query.T
    result = torch.where(marginal>0, numerator/denominator, prior)
    return marginal.T, numerator.T, result.T


def scores(query, photo, base, spatial_codes, wrong):
    profile, other, _, _ = spatial_codes
    own = (query@photo.T)*base
    mass, joint, proposed = condition(query, photo, profile)
    opposite = condition(query, photo, 2-profile)[2]
    outside = condition(query, photo, other)[2]
    shuffled = condition(query, photo, profile[:, :, wrong])[2]
    return dict(base=base, own=own, shared=2*mass*own, joint=2*joint*base,
                conditional=proposed*base, opposite=opposite*base, outside=outside*base,
                wrong_word=shuffled*base), mass
