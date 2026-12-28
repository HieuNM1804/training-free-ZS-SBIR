"""A score difference against exactly the same photo with an uninformative query."""

import torch


KEYS = ("own", "release", "concentrate", "no_shift", "no_collision", "photo_average",
        "raw", "peeled", "relative", "geometry")
BINS = ("all", "head", "tail")
FIELDS = ("bracketed", "positives", "width", "delta", "photo", "joint", "lower", "upper",
          "bracket_win", "flips_plus", "flips_minus")


def interventions(z):
    c = z["concentration"]
    base,cy = z["own"],z["photo"]
    h = cy-c
    return dict(own=base,release=base*(1+h),concentrate=base*(1-h),no_shift=base*(1-c),
                no_collision=base*(1+cy),photo_average=base*cy,raw=base*c,
                peeled=c-cy,relative=z["relative"]/(1+z["relative"]),geometry=z["geometry"])


def matched(scores, z, labels, target, top):
    # There is no sign ambiguity because only positive baseline scores can enter this audit.
    base = scores["own"]
    positive = labels[:,None]==target[None]
    rank = base.argsort(dim=1,descending=True,stable=True).argsort(1)
    order = base.masked_fill(positive,torch.inf)
    wrong,idx = order.sort(dim=1,stable=True)
    positions = torch.searchsorted(wrong.contiguous(),base.contiguous())
    accept = positive & (positions>0) & (positions<(~positive).sum(1)[:,None])
    a,b = torch.where(accept)
    j = positions[a,b]
    low,high = idx[a,j-1],idx[a,j]
    valid = base[a,low]>0
    a,b,low,high = [v[valid] for v in (a,b,low,high)]
    left,right,ref = [base[a,k].log() for k in (low,high,b)]
    t = (ref-left)/(right-left)
    def diff(x):
        return x[a,b]-(1-t)*x[a,low]-t*x[a,high]
    photo, c = diff(z["photo"]),diff(z["concentration"])
    d = z["photo"]-z["concentration"]
    def win(v):
        return (v>0).double()+.5*(v==0).double()
    def flips(score):
        return win(score[a,b]-score[a,low])+win(score[a,b]-score[a,high])
    def panel(selection):
        use = selection[a,b]
        total = torch.bincount(a[use],minlength=len(labels))
        count = (selection&positive).sum(1)
        def avg(x):
            return torch.zeros(len(labels),device=base.device,dtype=base.dtype).scatter_add_(
                0,a[use],x[use])/total.clamp_min(1)
        fields = (right-left,photo-c,photo,c,win(d[a,b]-d[a,low]),win(d[a,b]-d[a,high]),
                  win(photo-c),flips(scores["release"])-flips(base),flips(scores["concentrate"])-flips(base))
        return torch.stack((total,count,*[avg(x) for x in fields]),1)
    return torch.stack((panel(torch.ones_like(positive)),panel(rank<top),panel(rank>=top)),1)
