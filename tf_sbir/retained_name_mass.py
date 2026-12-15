"""How much of an agreement keeps a photo's original name probabilities intact?"""

import torch


KEYS = ("own","retained","moved","sketch","intersection","bhattacharyya","second",
        "spectrum","scrambled","independent","energy")
FIELDS = ("collision","retained","joint","y_norm","affinity","shift","relative","sketch_overlap")


def table(p,y,g,wrong):
    """Keep the mass accepted under both the original law and the agreement tilt."""
    w = p@y.T
    m = p[:,None]*y[None]
    matched = torch.minimum(m, w[:,:,None]*y[None]).sum(-1)
    switched = torch.minimum(m, w[:,:,None]*p[:,None]).sum(-1)
    prior = torch.minimum(p[:,None],y[None]).sum(-1)
    # Equal spectra, incorrect association of the original photo with the agreed name.
    sham = torch.minimum(m, w[:,:,None]*y[:,wrong][None]).sum(-1)
    order = m.sort(dim=2,descending=True).values
    spectrum = torch.minimum(order,w[:,:,None]*y.sort(dim=1,descending=True).values[None]).sum(-1)
    affinity = (p.sqrt()@y.T).square()
    independent = (p.sqrt()@y.sqrt().T).square()
    collision = (p.square()@y.square().T)/w.square()
    energy = y.square().sum(1)[None]
    scores = dict(own=w,retained=matched,moved=w-matched,sketch=switched,
                  intersection=w*prior,bhattacharyya=affinity,second=w*collision,
                  spectrum=spectrum,scrambled=sham,independent=w*independent,energy=w*energy)
    shift = .5*(m-w[:,:,None]*y[None]).abs().sum(-1)
    err = torch.stack(((w-shift-matched).abs().max(),(matched-w).amax(),
                       (matched-spectrum).amax(),(affinity-w).amax(),
                       (sham-spectrum).amax()))
    return {k:v*g for k,v in scores.items()},err,torch.stack((collision,matched/w,w,energy.expand_as(w),
                                                                    affinity/w,shift/w,collision/energy,
                                                                    switched/w),2)
