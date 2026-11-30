import itertools
import numpy as np
from scipy.special import gammaln,logsumexp

def likelihood(c,k):
    positive=np.asarray(c)[np.asarray(c)>0]
    alpha=1/np.asarray(k,dtype=float)
    return -gammaln(np.sum(c)+1)+(gammaln(positive[:,None]+alpha)-gammaln(alpha)).sum(0)

def integrated(*counts):
    kmax=len(counts[0]);u=int(np.logical_or.reduce([c>0 for c in counts]).sum())
    k=np.arange(max(u,1),kmax+1)
    weight=gammaln(k+1)-gammaln(k-u+1)-gammaln(kmax+1)+gammaln(kmax-u+1)-np.log(kmax)
    return float(logsumexp(weight+sum(likelihood(c,k) for c in counts)))

def common(c):
    alpha=1/len(c)
    return float(-gammaln(c.sum()+1)+(gammaln(c+alpha)-gammaln(alpha)).sum())

def score(a,b):
    return integrated(a,b)-integrated(a)-integrated(b)

def brute(*counts):
    n=len(counts[0]);values=[]
    for k in range(1,n+1):
        logprior=-np.log(n)-gammaln(n+1)+gammaln(k+1)+gammaln(n-k+1)
        for subset in itertools.combinations(range(n),k):
            if any(np.any(np.delete(c,subset)>0) for c in counts):continue
            value=logprior
            for c in counts:
                a=1/k;value+=-gammaln(c.sum()+1)+sum(gammaln(c[i]+a)-gammaln(a) for i in subset)
            values.append(value)
    return float(logsumexp(values))

def fixture():
    a=np.array([4,1,0,0]);b=np.array([1,5,0,0]);c=np.array([0,0,4,2]);zero=np.zeros(4)
    errors=[abs(integrated(*items)-brute(*items)) for items in [(a,),(b,),(a,b),(a,c),(zero,),(a,zero),(zero,zero)]]
    empty=abs(integrated(zero));order=abs(score(a,b)-score(b,a))
    assert max(errors+[empty,order])<1e-12
    return dict(support_enumeration_max_error=max(errors),empty_evidence_error=empty,domain_order_error=order,same_observed_support_factor=score(a,b),disjoint_observed_support_factor=score(a,c))
