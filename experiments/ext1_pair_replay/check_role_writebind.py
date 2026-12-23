"""Numerical checks for the independent patch product and its invariances."""
import torch as t
from .role_writebind import independent


def test():
    gen = t.Generator().manual_seed(42)
    for n in (2, 7, 49):
        for h in (1, 12):
            att = (3*t.randn(3,h,n,n+1,dtype=t.double,generator=gen)).softmax(-1)
            v = t.randn(3,h,n,8,dtype=t.double,generator=gen)
            a = att[:,:,:,1:]
            u = independent(a)
            r, c = a.sum(-1,keepdim=True), a.sum(-2,keepdim=True)
            m = r.sum(-2,keepdim=True)
            t.testing.assert_close(u.sum(-2,keepdim=True),c)
            t.testing.assert_close(u.sum(-1,keepdim=True),r)
            t.testing.assert_close(u,independent(u))
            t.testing.assert_close(((a-u)@v).sum(-2),t.zeros_like(v[:,:,0]))
            shift = t.randn(3,h,1,8,dtype=t.double,generator=gen)
            t.testing.assert_close((a-u)@(v+shift),(a-u)@v)
            t.testing.assert_close(u@v,r*((c/m)@v))
            i, j = t.randperm(n,generator=gen), t.randperm(n,generator=gen)
            t.testing.assert_close(independent(a[:,:,i][:,:,:,j]),u[:,:,i][:,:,:,j])
            mi = (a*(a/u).log()).sum((-1,-2),keepdim=True)/m
            ent = lambda x: -(x*x.log()).sum((-1,-2),keepdim=True)
            t.testing.assert_close(mi,ent(r/m)+ent(c/m)-ent(a/m))
    print('Attention product: both marginals, writes, independent indexing, value origin, MI OK')


if __name__ == '__main__':
    test()
