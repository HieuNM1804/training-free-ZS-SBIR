"""A certificate for reweighting an ordered query, holding both photos fixed."""
import numpy as np

def certificate(q,good,bad):
    q=np.asarray(q,dtype=float);good=np.asarray(good,dtype=float);bad=np.asarray(bad,dtype=float)
    assert q.ndim==1 and q.shape==good.shape==bad.shape and len(q)>0
    assert np.isfinite([q,good,bad]).all() and q.min()>=0 and q.max()>0
    idx=np.argsort(-q,kind='stable');v=q[idx];delta=(good-bad)[idx]
    gaps=v-np.r_[v[1:],0.];ends=np.r_[v[1:]<v[:-1],True]
    cumulative=np.cumsum(delta);np.testing.assert_allclose(gaps@cumulative,q@(good-bad),atol=1e-11)
    peaks=np.where(ends,cumulative,-np.inf);i=int(peaks.argmax())
    return float(peaks[i]),i+1

if __name__=='__main__':
    from scipy.optimize import linprog
    rng=np.random.default_rng(42);flips=0
    for it in range(1000):
        n=int(rng.integers(2,21));q=rng.integers(1,7,n).astype(float);x,y=rng.random((2,n));x/=np.linalg.norm(x);y/=np.linalg.norm(y)
        m,k=certificate(q,x,y);s=np.argsort(-q);C=np.diff(np.eye(n),axis=0);eq=np.diff(q[s])==0
        sol=linprog((y-x)[s],A_ub=C,b_ub=np.zeros(n-1),A_eq=np.r_[np.eye(n)[:1],C[eq]],b_eq=np.r_[1.,np.zeros(eq.sum())],bounds=(0,1))
        assert sol.success and abs(sol.fun+m)<1e-10
        flips+=int(m>0 and q@(x-y)<0)
    print('verified',it+1,'synthetic LPs, feasible reversals',flips)
