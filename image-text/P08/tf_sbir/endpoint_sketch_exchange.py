"""Swap exactly one sketch channel in a fixed matched pair after retrieval has finished."""

import torch


FIELDS = ("own", "redraw", "peer", "different", "redraw_win", "peer_win", "different_win")
KEYS = ("conditional", "unconditional", "direction", "joint", "word", "detail", "energy",
        "invariant", "b1", "cosine", "shuffled", "shuffled_detail", "native", "diversity")


def panels(labels, src, rows):
    equal = src[rows,None]==src[None]
    cls = labels[rows,None]==labels[None]
    count = torch.bincount(src)[src]
    ref = 1/count.double()
    keep = torch.arange(len(src),device=src.device)[None]!=rows[:,None]
    out = []
    for mask in (equal&keep,cls&~equal,~cls):
        w = ref[None]*mask
        out.append(w/w.sum(1,keepdim=True).clamp_min(1e-12))
    return out


def summarize(s,rows,groups):
    own = s.gather(1,rows[:,None])
    win = (s<own).double()+.5*(s==own).double()
    return torch.stack([own[:,0]]+[(s*w).sum(1) for w in groups]+[(win*w).sum(1) for w in groups],1)


def exchanges(s,p,y,basis,profile,spherical,wrong,rows,remember=False):
    # s,p are the independent donor pool. Each row photo and its evidence stay fixed.
    coords = ((s[rows,None]@basis)[:,0])
    powers = (coords[:,None]@profile)[:,0].square()
    overlap = y@p.T
    joint = (y*powers)@p.T
    out = {"conditional":joint/overlap}
    if not remember:
        return out["conditional"]
    out.update(word=overlap,joint=joint,unconditional=powers@p.T,
               shuffled=((y*powers[:,wrong])@p.T)/overlap,
               diversity=1-(y.square()@p.square().T)/overlap.square())
    out["direction"] = (coords[:,None]@profile)[:,0]@p.T
    coeff = p[rows]*y
    coeff = coeff/coeff.sum(1,keepdim=True)
    def quad(matrix):
        z = basis@matrix@basis.transpose(1,2)
        return z.flatten(1)@(s[:,:,None]*s[:,None,:]).flatten(1).T
    for key,b in (("detail",profile),("shuffled_detail",profile[:,:,wrong])):
        out[key] = quad((b*coeff[:,None])@b.transpose(1,2))
    out["invariant"] = quad(spherical)
    out["energy"] = quad(torch.eye(3,dtype=s.dtype,device=s.device))
    return out
