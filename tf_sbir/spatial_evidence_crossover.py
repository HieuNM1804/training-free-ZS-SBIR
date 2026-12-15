"""A diagnostic for the interaction between the lexical head and the map provider."""

import torch

from tf_sbir.word_spatial_agreement import agreement


def evidence(detail, basis, profile):
    # Shape (images with maps, detail images, vocabulary).
    return agreement((detail@basis)@profile)/2


def response(laws, probability):
    """Gini impurity and TV under a fixed observation, for every readout."""
    p = laws.double()
    p = p/p.sum(-1, keepdim=True)
    z = p*probability.double()[:, None]
    post = z/z.sum(-1, keepdim=True)
    return torch.stack((1-p.square().sum(-1), .5*(post-p).abs().sum(-1),
                        z.sum(-1)), dim=-1)


def pair_probability(detail, provider, prompt):
    dot = ((detail[:, None]@provider["basis"])@provider["profile_"+prompt])[:, 0]
    return agreement(dot)/2


def ratio(p, y, c):
    """log Z_y minus log Z_p, both on one and the same observation C."""
    return (y*c).sum(-1).log()-(p*c).sum(-1).log()


def diagnostics(q, g, perm):
    # The controls compare a single factor, never average retrieval scores.
    p, y = q["law"][:, -1], g["law"][:, 3]
    c = evidence(q["detail"], g["basis"], g["profile_p"])
    rev = evidence(g["detail"], q["basis"], q["profile_p"])
    zq = (c*p[None]).sum(-1).T
    zg = (c*y[:, None]).sum(-1).T
    wrong = ratio(p[None], y[:, None], c[:, :, perm]).T
    direct = zg.log()-zq.log()
    reciprocal = ratio(p[:, None], y[None], rev)
    return dict(photo=zg, sketch=zq, ratio=direct, shuffle=wrong,
                reverse=reciprocal, difference=direct-reciprocal)


def compare(scores, true, labels, photos, is_source):
    own = scores.gather(1, true[:, None])
    same = labels[:, None]==photos[None]
    same.scatter_(1, true[:, None], False)
    win = (scores<own).float()+.5*(scores==own)
    out = [own[:, 0]]
    for mask in (same, same & is_source[None], same & ~is_source[None]):
        n = mask.sum(1)
        out.extend(((scores*mask).sum(1)/n, (win*mask).sum(1)/n))
    return torch.stack(out, 1)
