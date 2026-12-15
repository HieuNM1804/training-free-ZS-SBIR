"""Decompose the word moment into its rotation invariant component and a directional residual."""

import torch


NAMES = ("word", "invariant", "residual", "photo", "photo_residual", "assignment",
         "assignment_residual", "name_only", "scrambled", "raw_word")


def scores(p, y, detail, basis, profile, spherical, shuffle):
    x = detail@basis
    e = x.square().sum(-1)
    t = (x@profile).square()
    signal = (t*(y[:,None]*p[None])).sum(2)
    w = p@y.T
    # With no overlap the orientation evidence is undefined. Only the diagnostic
    # uses the direct normalized value. The retrieval score below is linear in w.
    weight = (y[:,None]*p[None]).sum(2)
    word = signal/weight.clamp_min(torch.finfo(t.dtype).tiny)
    inv = ((x@spherical)*x).sum(-1)
    photo = (t*y[:,None]).sum(2)
    assigned = t.mean(-1)
    scrambled = (t[:,:,shuffle]*(y[:,None]*p[None])).sum(2)/weight.clamp_min(torch.finfo(t.dtype).tiny)
    panels = dict(word=1.5*word-.5*e, invariant=1.5*inv-.5*e, residual=word-inv,
                  photo=1.5*photo-.5*e, photo_residual=photo-inv, assignment=1.5*assigned-.5*e,
                  assignment_residual=assigned-inv, name_only=word-photo, scrambled=scrambled-inv,
                  raw_word=word)
    err = torch.stack(((weight.T-w).abs().max(), (word-e).amax(), (-word).amax(), (inv-e).amax(),
                       (-inv).amax(), (panels["residual"]-panels["name_only"]-
                                       panels["photo_residual"]).abs().max()))
    return {k:v.T for k,v in panels.items()}, w, err, weight.min()
