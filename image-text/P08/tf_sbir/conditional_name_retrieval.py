"""One-pass CLIP retrieval using per-name residual evidence and a reusable photo index."""

import torch
from torch.nn import functional as F

from tf_sbir.residual_word_exchange import planes
from tf_sbir.static_patch_retrieval import StaticPatchRetrieval


def index(probability, axes):
    """Store linear-size descriptors. The pivot's contribution is computed directly."""
    p = F.normalize(probability.double(), p=1, dim=1)
    x = p.sqrt()
    i = p.argmax(1, keepdim=True)
    ignored = x.scatter(1, i, 0.)
    tail = F.normalize(ignored, dim=1, eps=torch.finfo(x.dtype).tiny)
    # The largest value is treated separately, so every other denominator is safe.
    factor = p.scatter(1, i, 0.)
    factor = factor / (1-factor).sqrt()
    diagonal = p.gather(1, i)
    n = p.shape[1]
    center = factor*(x.sum(1, keepdim=True)-x)
    center.scatter_(1, i, diagonal*tail.sum(1, keepdim=True))
    joint = [center/(n-1)**.5]
    for frame in axes.unbind(1):
        z = factor*(x@frame.T)
        z.scatter_(1, i, diagonal*(tail*frame[i[:, 0]]).sum(1, keepdim=True))
        joint.append(z)
    return {"probability": p, "square_root": x, "index": i[:, 0], "unit_tail": tail,
            "nonpivot": factor, "correction": torch.cat(joint, dim=1)}


def ratio(a, b):
    """Expectation over coinciding words. Evaluate pivot against pivot without a division."""
    p, y = a["probability"], b["probability"]
    x, z = a["square_root"], b["square_root"]
    i, j = a["index"], b["index"]
    ai, bj = a["unit_tail"], b["unit_tail"]
    u, v = a["nonpivot"], b["nonpivot"]
    h = (x@z.T)*(u@v.T) - (u*x)@(v*z).T
    pi, yj = p.gather(1, i[:, None]), y.gather(1, j[:, None])
    h += (ai@z.T)*pi*v[:, i].T
    h += (x@bj.T)*u[:, j]*yj.T
    h += (ai@bj.T)*pi*yj.T*(i[:, None]==j[None])
    h -= a["correction"]@b["correction"].T
    return h/(p@y.T).clamp_min(torch.finfo(x.dtype).tiny)


class ConditionalNameRetrieval(StaticPatchRetrieval):
    """Each descriptor depends on one RGB image, the static model and the same fixed references."""

    @torch.inference_mode()
    def __init__(self, checkpoint, anchors, reference_batches, assets=None):
        super().__init__(checkpoint, anchors, reference_batches, assets)
        self.axes_by_name = planes(self.nouns.draw, self.nouns.photo)

    @torch.inference_mode()
    def encode(self, images, role):
        features = super().encode(images, role)
        features.update(index(features["lexical"], self.axes_by_name))
        return features

    @staticmethod
    @torch.inference_mode()
    def scores(sketches, photos):
        previous = StaticPatchRetrieval.scores(sketches, photos)
        return (previous*(1+ratio(sketches, photos))).float()
