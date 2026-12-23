"""Numerical unit tests for signed tail intervals on toy Markov matrices only."""
import numpy as np

def verify():
    rng=np.random.default_rng(42)
    def tv(x):return np.abs(x).sum(-1)/2
    for i in range(128):
        n=2+i%9;s=1+i%7
        t=rng.dirichlet(np.ones(s),n)
        if i%4==0:t[:]=t[0]
        u=np.ones(n)/n
        e=rng.uniform(.01,1,(n,1))
        if i%4==1:e*=.001
        q=rng.dirichlet(np.ones(n),n)*(1-e);r=t*e
        delta=rng.dirichlet(np.ones(n),12)-u
        exact=tv(delta@np.linalg.solve(np.eye(n)-q,r))
        c=u@t;rho=tv(t-c).max();bound=tv(delta)*tv(t[:,None]-t).max()
        assert (exact<=bound+1e-11).all()
        if i%4==0:assert exact.max()<1e-11
        b=np.zeros((12,s));tail=delta
        for k in range(1,33):
            b,tail=b+tail@r,tail@q
            if k in (8,32):
                center=tv(b+tail.sum(1,keepdims=True)*c)
                assert (abs(center-exact)<=2*tv(tail)*rho+1e-11).all()
    print('128 toy kernels OK')

if __name__=='__main__':verify()
