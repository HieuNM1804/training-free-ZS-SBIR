"""Compare score methods on photos matched by baseline text score and negative noun."""
import numpy as np


def sign_wins(scores,text,positive,negative):
    negative=negative[np.argsort(text[negative],kind="stable")]
    values=text[negative]
    low=np.searchsorted(values,text[positive],side="left")-1
    high=np.searchsorted(values,text[positive],side="right")
    keep=(low>=0)&(high<len(negative))
    if not keep.any():
        return 0, np.zeros(len(scores))
    pos=positive[keep]
    below=negative[low[keep]]
    above=negative[high[keep]]
    total=(.5+(.25*np.sign(scores[:,pos]-scores[:,below])+.25*np.sign(scores[:,pos]-scores[:,above]))).sum(1)
    assert total[0]==len(pos)*.5
    return len(pos),total


def matched(scores,targets,foils):
    pos=np.flatnonzero(targets)
    neg=np.flatnonzero(~targets)
    count,totals=sign_wins(scores,scores[0],pos,neg)
    conditional=0
    within=np.zeros(len(scores))
    for h in np.unique(foils[pos]):
        n,w=sign_wins(scores,scores[0],pos[foils[pos]==h],neg[foils[neg]==h])
        conditional+=n
        within+=w
    return ((count,totals/count if count else np.full(len(scores),np.nan)),
            (conditional,within/conditional if conditional else np.full(len(scores),np.nan)))
