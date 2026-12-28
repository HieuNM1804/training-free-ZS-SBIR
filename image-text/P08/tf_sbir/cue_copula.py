"""Estimate redundancy between word agreement and visual matching on fixed unlabeled photographs."""

import torch
from torch.nn import functional as F


def normal_scores(sorted_rows,x):
    x=x.contiguous()
    lo=torch.searchsorted(sorted_rows,x)
    hi=torch.searchsorted(sorted_rows,x,right=True)
    return torch.special.ndtri((lo+hi+1).float()/(2*(sorted_rows.shape[1]+1)))


def calibration(words,visual,reference_words):
    # Conditioning uses the frozen model's 601-way soft readout of each anchor.
    # No reference category labels or unseen examples participate in these moments.
    a=words.sort(dim=1).values.contiguous();b=visual.sort(dim=1).values.contiguous()
    x=normal_scores(a,words);y=normal_scores(b,visual)
    x=x-x.mean(1,keepdim=True);y=y-y.mean(1,keepdim=True)
    xx=x.square().mean(1);yy=y.square().mean(1);xy=(x*y).mean(1)
    joint=xy/(xx*yy).clamp_min(1e-15).sqrt()
    null=(x*y.roll(971,1)).mean(1)/(xx*yy).clamp_min(1e-15).sqrt()
    freq=reference_words.mean(0).clamp_min(1e-20)
    xm=(x@reference_words)/len(reference_words)
    ym=(y@reference_words)/len(reference_words)
    wx=(xx-(xm.square()/freq).sum(1)).clamp_min(1e-12)
    wy=(yy-(ym.square()/freq).sum(1)).clamp_min(1e-12)
    within=(xy-(xm*ym/freq).sum(1))/(wx*wy).sqrt()
    # One independent pseudo-observation regularizes the boundary correlations.
    shrink=len(reference_words)/(len(reference_words)+1)
    return {"words":a,"visual":b,"global":(shrink*joint).clamp(-.9999,.9999),
            "within":(shrink*within).clamp(-.9999,.9999),"shuffled":(shrink*null).clamp(-.9999,.9999)}


def log_ratio(frame,words,visual):
    x=normal_scores(frame["words"],words)
    y=normal_scores(frame["visual"],visual)
    result={}
    for name in ("global","within","shuffled"):
        r=frame[name][:,None]
        rem=1-r.square()
        result[name]=-.5*rem.log()+(2*r*x*y-r.square()*(x.square()+y.square()))/(2*rem)
    return result


def apply(log_weight,raw):
    # Fixed signed logistic map stores unbounded odds in the canonical evaluator's
    # interval. A zero density correction preserves the complete original order.
    return torch.sign(raw)*torch.sigmoid(raw.abs().clamp_min(1e-38).log()+log_weight)
