"""Check off-diagonal independence, including the entropy decomposition."""
import torch as t
from .role_writeoff import offdiag
from .role_writebind import independent


def test():
    g = t.Generator().manual_seed(42)
    kl = lambda x,y: (x*(x/y).log()).sum((-1,-2))/x.sum((-1,-2))
    for size in [4, 7, 49]:
        a = t.randn(6, 12, size, size+1, generator=g, dtype=t.double).softmax(-1)[...,1:]
        b, p = offdiag(a), independent(a)
        t.testing.assert_close(b.diagonal(dim1=-2,dim2=-1), a.diagonal(dim1=-2,dim2=-1), atol=0, rtol=0)
        for k in (-2,-1):
            t.testing.assert_close(b.sum(k),a.sum(k),atol=1.e-11,rtol=0)
        t.testing.assert_close(kl(a,p),kl(a,b)+kl(b,p),rtol=0,atol=1.e-10)
        t.testing.assert_close(p,offdiag(p))
        t.testing.assert_close(b,offdiag(b))
        t.testing.assert_close(b[...,0,2]*b[...,1,3],b[...,0,3]*b[...,1,2],atol=1.e-12,rtol=0)
        perm = t.randperm(size,generator=g)
        t.testing.assert_close(b[:,:,perm][:,:,:,perm],offdiag(a[:,:,perm][:,:,:,perm]))
    print('Off-diagonal independence: margins, fixed self, KL, minors and equivariance OK')


if __name__ == '__main__':
    test()
