"""Post-retrieval diagnostic. Every deletion applies to the same word across all candidates."""

import torch


def outrank(score,correct):
    best=score.masked_fill(~correct,-torch.inf).amax(-1)
    return ((score>best.unsqueeze(-1))&~correct).sum(-1)


def all_words(p,y,geom,correct,k,chunk=32):
    # Each counterfactual removes only a contribution to the word score.
    # The factor 1/(1-p_w) is constant over photos and leaves ranks unchanged.
    p=p.double()
    y=y.double()
    geom=geom.double()
    overlap=p@y.T
    total=geom*overlap
    before=outrank(total,correct)
    assert (total.masked_fill(~correct,-torch.inf).amax(1)>0).all()
    best_true=total.masked_fill(~correct,-torch.inf).argmax(1)
    wrong=total.masked_fill(correct,-torch.inf).topk(k,1).indices
    files=torch.stack([wrong[:,0],wrong[:,-1],best_true,total.argmax(1)],1)
    terms=p[:,None,:]*y[files]
    leading=terms.argmax(2)
    # A float64 dot product can round off the entire tail for a near point mass.
    # Replace any ill-conditioned subtraction by a fresh nonnegative sum.
    counts=[]
    repaired=0
    for j in range(0,p.shape[1],chunk):
        sl=slice(j,j+chunk)
        portions=p[:,sl,None]*y[:,sl].T[None]
        remaining=overlap[:,None,:]-portions
        tiny=(remaining<1e-9*overlap[:,None,:]).nonzero(as_tuple=False)
        repaired+=len(tiny)
        for t in range(0,len(tiny),4096):
            row,word,col=tiny[t:t+4096].unbind(1)
            v=p[row]*y[col]
            v.scatter_(1,(word+j)[:,None],0.)
            remaining[row,word,col]=v.sum(1)
        counts.append(outrank(geom[:,None,:]*remaining,correct[:,None,:]))
    after=torch.cat(counts,1)
    winners=torch.cat([p.argmax(1,keepdim=True),leading],1)
    topword_mass=p.gather(1,winners)
    expected=((after<k)*p).sum(1)/p.sum(1)
    effect=after.gather(1,winners)
    # Minimum and number are descriptive upper bounds using all labels.
    summary=torch.stack([before,after.amin(1),after.amax(1),after.argmin(1),after.argmax(1),
                         (after<k).sum(1)],1)
    return summary,winners,effect,topword_mass,expected,after<k,repaired
