"""Small analytic checks, including positional permutations and the zero-radius limit."""
import torch as t
from . import role_bindingdepth as b, role_inputradius as r, role_readspread as s
from .role_energyclamp import bisect


def test():
    gen = t.Generator().manual_seed(42)
    rand = lambda *sh: t.randn(*sh, generator=gen,dtype=t.double)
    for n in (5,49):
        a = rand(3,n,31)
        a[:,0] = 3.
        info,err = r.decomp(a,1.e-5)
        assert err.max()<1.e-10 and info.isfinite().all()
        assert (info[:,-1]==0).all()
        q,k = rand(3,3,n,7),rand(3,3,n+1,7)
        d = b.decompose(a,q,k,True)
        perm = t.randperm(n,generator=gen)
        k1 = t.cat((k[:,:,:1],k[:,:,perm+1]),2)
        t.testing.assert_close(d,b.decompose(a[:,perm],q[:,:,perm],k1,True))
        w = b.decompose(a,q+rand(3,3,1,7),k+rand(3,3,1,7),True)
        t.testing.assert_close(d[...,2:7],w[...,2:7])
        d2 = b.decompose(a*2,q*2,k*2,True)
        t.testing.assert_close(d[...,4:7],d2[...,4:7])
        t.testing.assert_close(d[...,2]+t.tensor(16.,dtype=t.double).log(),d2[...,2])
        l = rand(3,3,n)
        t.testing.assert_close(s.concentration(l),s.concentration(l+rand(3,3,1)))
        v = rand(3,3,n,7)
        v[0] = 0
        v[1] = 1
        new, rho, bad, e = bisect(v)
        assert int(bad)==2 and float(e.max())<1.e-10
        t.testing.assert_close(new[:2],v[:2])
        t.testing.assert_close(new,bisect(new)[0])
        t.testing.assert_close(new[:,:,perm],bisect(v[:,:,perm])[0])
    print('Spread, shift and scale identities, zero radius, permutations, energy clamp OK')


if __name__ == '__main__':
    test()
