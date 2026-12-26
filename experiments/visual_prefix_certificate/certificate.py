"""Evaluator only. No query labels or sampled indices return to the encoder."""
import numpy as np

def sample_pairs(order,rel,seed,count=64):
    rng=np.random.default_rng([42,int(seed)])
    v=rel[order];neg=order[~v];pos=order[v];R=len(pos)
    ranks=np.flatnonzero(v)+1;before=ranks-np.arange(1,R+1)
    loss=before/(R*ranks);L=loss.sum()
    if not L:return None
    j=rng.choice(R,size=count,p=loss/L)
    return pos[j],neg[rng.integers(before[j])],ranks[j]/(R+before[j]),L

def diagnose(q,photos,order,rel,seed,scores,count=64):
    R=int(rel.sum());z=sample_pairs(order,rel,seed,count)
    if z is None:return np.zeros(9)
    a,b,fac,L=z
    ix=np.argsort(-q,kind='stable');boundaries=np.r_[q[ix][1:]<q[ix][:-1],True]
    d=(photos[a].astype(float)-photos[b].astype(float))[:,ix]
    s=np.cumsum(d,axis=1)[:,boundaries]
    # Bound double accumulation error well above gamma_n times both L1 norms.
    tol=8*len(q)*np.finfo(float).eps*np.sqrt(len(q))
    peak=s.max(axis=1);stuck=peak < -tol;maybe=np.abs(peak)<=tol
    actual=np.sum(q[ix]*d,axis=1);delta=scores[a].astype(float)-scores[b]
    assert np.max(np.abs(actual-delta))<1e-5
    assert (actual[stuck]<0).all()
    pairs=np.unique(np.c_[a[stuck],b[stuck]],axis=0)
    counts=np.sort(np.bincount(pairs[:,0],minlength=len(rel))[rel]);j=np.arange(1,R+1)
    return np.array([L,L*stuck.mean(),L*(stuck*fac).mean(),L*maybe.mean(),
                     1-np.mean(j/(j+counts)),L*(actual>=0).mean(),len(pairs),
                     L*(delta==0).mean(),np.max(np.abs(actual-delta))])
