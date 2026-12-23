"""Numerical checks with artificial vectors for post-ranking interventions."""
import numpy as np


def test():
    rng=np.random.default_rng(42)
    m=rng.dirichlet(np.ones(13))
    q=rng.dirichlet(m+1)
    g=rng.dirichlet(m+1,size=19)
    T=rng.normal(size=(13,5))
    T=T-m@T
    x=rng.normal(size=5)
    x/=np.linalg.norm(x)
    U=T-np.outer(T@x,x)
    def angle(a,b):
        return a@b/np.linalg.norm(a)/np.linalg.norm(b)
    for i in range(len(m)):
        keep=np.arange(len(m))!=i
        z=q/np.sqrt(m)
        y=g/np.sqrt(m)
        R=z[keep]@y[:,keep].T
        G=R/(1-g[:,i])
        p=g[:,keep]/g[:,keep].sum(1,keepdims=True)
        np.testing.assert_allclose(G,p@(q[keep]/m[keep]))
        np.testing.assert_allclose(G/(1-q[i]),p@(q[keep]/q[keep].sum()/m[keep]))
        c=q[i]/m[i]
        np.testing.assert_allclose(G,(y@z-c*g[:,i])/(1-g[:,i]))
        a=angle(U[i],q@U-q[i]*U[i])
        b=angle(U[i],q[keep]@U[keep])
        np.testing.assert_allclose(a,b,atol=1.e-12)
        r=q.copy()
        r[i]*=50
        r/=r.sum()
        np.testing.assert_allclose(a,angle(U[i],r@U-r[i]*U[i]),atol=1.e-12)
    # Rounding can remove both neighbors without explaining any initial
    # precision loss from the other higher-scoring negatives.
    scores=np.array([.03,.02,.01,3.e-8,2.e-8,1.e-8],dtype='f')
    assert scores[-3]>scores[-2]>scores[-1]
    assert len(set(((1+scores[-3:])*.5).tolist()))==1
    assert 1/4>1/6 and 1-1/4>.7


if __name__=='__main__':
    test()
