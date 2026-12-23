"""Tests for the exact decomposition of the independent pair control."""
from .role_pairvariance import t, split, move, rd


def test():
    t.set_num_threads(1)
    gen = t.Generator().manual_seed(42)
    rand = lambda *s: t.randn(*s,dtype=t.double,generator=gen)
    for n,h in [(2,1),(5,3),(49,12)]:
        v = rand(5,h,n,4)
        v[1] = v[1,:,:1].clone()
        v[2,:,0] = v[2,:,1]
        a = rand(5,h,n).softmax(-1)
        a[0] = 1./n
        a[3] = 0
        a[3,:,0] = 1.
        op = dict(out=rand(4*h,4*h),gain=rand(4*h),proj=rand(4*h,11))
        ix = t.triu_indices(n,n,1)
        i,j = ix
        net,dev,err = split(v,a,op,ix)
        full, target, _ = move.messages(v,a,op,'independent')
        assert err<1.e-10 and t.isfinite(dev).all() and t.isfinite(net).all()
        t.testing.assert_close(net.mT@net+dev.mT@dev, rd.radial(full))
        x = full.reshape(len(v),n,n,-1)
        r = x[:,i,j].norm(dim=2)+x[:,j,i].norm(dim=2)
        t.testing.assert_close((net*r.sqrt()[:,:,None]).sum(1),target)
        t.testing.assert_close(net[0],t.zeros_like(net[0]))
        t.testing.assert_close(dev[3],t.zeros_like(dev[3]))
        assert dev[0].norm() > 0
        assert net[1].norm()==0 and dev[1].norm()==0
        rev,other,_ = split(v,a,op,ix.flip(0))
        t.testing.assert_close(net, rev)
        t.testing.assert_close(dev, -other)
        perm = t.randperm(n,generator=gen)
        u,w,_ = split(v[:,:,perm],a[:,:,perm],op,ix)
        t.testing.assert_close(u.mT@u,net.mT@net)
        t.testing.assert_close(w.mT@w,dev.mT@dev)
    print('Pair decomposition, zero cases, reversal, uniform, one-hot, indexing and reconstruction OK')


if __name__=='__main__':
    test()
