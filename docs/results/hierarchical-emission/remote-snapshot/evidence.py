from functools import lru_cache
import itertools
import numpy as np
from scipy.special import gammaln,logsumexp
from scipy.integrate import quad

def convolve(a,b):
    out=np.full(len(a)+len(b)-1,-np.inf)
    for i in np.flatnonzero(np.isfinite(a)):
        out[i:i+len(b)]=np.logaddexp(out[i:i+len(b)],a[i]+b)
    return out

@lru_cache(None)
def stirling(n):
    p=np.array([0.])
    for j in range(n):p=convolve(p,np.array([np.log(j) if j else -np.inf,0.]))
    return p

def integrated(*counts):
    k=len(counts[0]);alpha=1/k;out=np.array([0.])
    for c in counts:assert np.all(c>=0) and np.all(c==np.floor(c))
    used=np.flatnonzero(np.logical_or.reduce([c>0 for c in counts]))
    for word in used:
        p=np.array([0.])
        for c in counts:p=convolve(p,stirling(int(c[word])))
        degrees=np.arange(len(p));p=p+gammaln(alpha+degrees)-gammaln(alpha)
        out=convolve(out,p)
    value=logsumexp(out-gammaln(1+np.arange(len(out))))
    return float(value-sum(gammaln(c.sum()+1) for c in counts))

def quadrature(*counts):
    def integrand(t):
        value=1.
        for c in counts:
            for prob,n in zip([t,1-t],c):
                for j in range(int(n)):value*=prob+j
            value/=np.exp(gammaln(c.sum()+1))
        return value/np.pi
    return quad(integrand,0,1,weight='alg',wvar=(-.5,-.5),epsabs=1e-13,epsrel=1e-13)[0]

def fixture():
    a=np.array([2,1]);b=np.array([1,3]);z=np.zeros(2,dtype=int)
    errors=[abs(np.exp(integrated(*v))-quadrature(*v)) for v in [(a,),(a,b),(a,z),(z,z)]]
    total=0.
    for x in itertools.product(range(2),repeat=2):
        for y in itertools.product(range(2),repeat=2):
            total+=np.exp(integrated(np.bincount(x,minlength=2),np.bincount(y,minlength=2)))
    order=abs(integrated(a,b)-integrated(b,a));empty=abs(integrated(z))
    assert max(errors+[abs(total-1),order,empty])<1e-12
    return dict(quadrature_error=max(errors),enumerated_sequence_total=total,domain_exchange_error=order,empty_error=empty)
