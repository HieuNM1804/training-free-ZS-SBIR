"""Tiny identities independent of the cached image and text tensors."""
import torch as t
from .role_zset import contour,temper


def test():
    gen=t.Generator().manual_seed(42)
    m=t.tensor([1.,1.,1.,2.,2.,8.,8.],dtype=t.double)
    m=m/m.sum()
    p=t.randn(32,7,generator=gen,dtype=t.double).softmax(1)
    p[2]=m
    p[1,:2]=p[1,:2].mean()
    g=p.flip(0)
    a=contour(p,m)
    s=p/m
    explicit=t.minimum(s[:,:,None],s[:,None,:])@m
    t.testing.assert_close(a,explicit)
    unif=contour(p,t.ones_like(m))
    t.testing.assert_close(unif,t.minimum(p[:,:,None],p[:,None,:]).sum(2))
    t.testing.assert_close(a[2],t.ones_like(m))
    t.testing.assert_close(a[:1],contour(p[:1],m))
    h,u,e=temper(p,m,a)
    assert e.max()<1.e-7 and u.min()>=0 and u.max()<=1
    for q,pi,r in zip(p,a,g):
        v,ids=(q/m).sort(descending=True)
        mu=m[ids].cumsum(0)
        prob=mu*(v-t.nn.functional.pad(v[1:],(0,1)))
        assert abs(float(prob.sum())-1)<1.e-12
        t.testing.assert_close((prob*r[ids].cumsum(0)).sum(),pi@r)
        t.testing.assert_close(((prob/mu)*r[ids].cumsum(0)).sum(),(q/m)@r)
    # Unequal split of the same lexical event must preserve the score.
    def split(x):
        return t.cat([x[...,:-1],.13*x[...,[-1]],.87*x[...,[-1]]],-1)
    t.testing.assert_close(contour(split(p),split(m))@split(g).T,a@g.T)
    assert not t.allclose(a@g.T,p@contour(g,m).T)


if __name__=='__main__':
    test()
