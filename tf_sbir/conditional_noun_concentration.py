"""Coincidence, given word agreement, with pre-declared controls at matched overlap."""

import torch


KEYS = ("w", "concentration", "photo", "relative", "geometry", "own", "replicate", "diffuse", "photo_only")
MATCH = ("concentration","photo","relative","geometry")
FIELDS = ("count","coverage","span","gap","loggap","win","lower","upper")


def measures(p,y,geometry):
    # r_i = p_i y_i / w is the posterior over an agreed word. c = P(two r draws agree).
    w = p@y.T
    c = (p.square()@y.square().T)/w.square()
    cy = y.square().sum(1)[None].expand_as(w)
    own = w*geometry
    return dict(w=w,concentration=c,photo=cy,relative=c/cy,geometry=geometry,
                own=own,replicate=own*c,diffuse=own*(1-c),photo_only=own*cy)


def paired_neighbours(z,labels,targets,exclude=None):
    """Nearest negatives bracketing each positive at equal log word agreement.

    Return summary rows per query. All neighbours are for analysis after scoring.
    Use a half weight if the pair ties exactly.
    """
    match = labels[:,None]==targets[None]
    mask = match if exclude is None else match&~exclude
    row,col = torch.where(mask)
    n = torch.bincount(row,minlength=len(match))
    w = z["w"].log()
    neg, order = torch.sort(w.masked_fill(match,torch.inf),dim=1,stable=True)
    # Vectorized lower bounds with row identities, including exact matches.
    rank = torch.searchsorted(neg.contiguous(),w.contiguous())
    right = rank[row,col]
    inside = (right>0)&(right<(~match).sum(1)[row])
    row,col,right = row[inside],col[inside],right[inside]
    high = order[row,right]
    low = order[row,right-1]
    total = torch.bincount(row,minlength=len(match))
    lo,hi,point = w[row,low],w[row,high],w[row,col]
    weight = (point-lo)/(hi-lo)
    assert (hi>lo).all() and (weight>=0).all() and (weight<=1).all()
    def avg(values):
        return torch.zeros(len(match),device=row.device,dtype=values.dtype).scatter_add_(
            0,row,values)/total.clamp_min(1)
    result = []
    for key in MATCH:
        v = z[key]
        larger = v[row,high]
        smaller = v[row,low]
        true = v[row,col]
        diff = true-((1-weight)*smaller+weight*larger)
        loggap = (torch.log(true)-(1-weight)*torch.log(smaller)-weight*torch.log(larger)
                  if key!="geometry" else diff)
        def win(x):
            return (x>0).double()+.5*(x==0).double()
        result.append(torch.stack((total.double(),total/n.clamp_min(1),avg(hi-lo),avg(diff),avg(loggap),
                                   avg(win(diff)),avg(win(true-smaller)),avg(win(true-larger))),1))
    return torch.stack(result,1)
