"""Compare decompositions against literal pair sums, including ties and redraws."""
from .role_rivalshift import t, losses, divide, decompose, summarize, swap


def test():
    t.set_num_threads(1)
    cl = t.arange(3).repeat_interleave(4)
    ip = t.arange(len(cl))
    inv = t.repeat_interleave(ip,t.tensor([1,2,3,1,2,3,2,3,2,1,4,3]))
    g = t.Generator().manual_seed(42)
    splits = [divide(cl,i) for i in [42,43]]
    views = t.stack([t.ones_like(cl),splits[0],1-splits[0],splits[1],1-splits[1]])
    results = []
    for r in [ip,inv]:
        x = t.randint(0,6,(len(inv),len(r)),generator=g).double()
        a,e = losses(x,inv,r,cl,views)
        assert e<1.e-10
        truth,err = swap.measure(x,inv,r,cl)
        t.testing.assert_close(1-a[0].sum(1),truth[:,0])
        for i,part in enumerate(views):
            for j,q in enumerate(inv):
                mass = part[r].double()*(r!=q)/r.bincount()[r]
                pos = mass*(cl[r]==cl[q])
                row = t.zeros(3,dtype=t.double)
                for p in t.where(pos>0)[0]:
                    before = (x[j]>=x[j,p])*mass
                    for c in range(3):
                        if c!=cl[q]:
                            row[c] += pos[p]/pos.sum()*before[cl[r]==c].sum()/before.sum()
                t.testing.assert_close(row,a[i,j])
        results.append(a)
    v,w = decompose(*results,inv,cl)
    assert w[0].sum(1).abs().max()<1.e-10
    t.testing.assert_close(v[:,0],2*(v[:,2]+v[:,3])-v[:,4])
    t.testing.assert_close(v[...,3],(4*v[...,2]-v[...,1])/3)
    z = t.randn(1,3,3,dtype=t.double,generator=g)
    u = z[:,cl[inv]]
    e = summarize(u,u,inv,cl)
    t.testing.assert_close(e,e[:,:,:1].expand_as(e))
    zz = t.randn(1,len(ip),3,dtype=t.double,generator=g)[:,inv]
    e = summarize(zz,zz,inv,cl)
    t.testing.assert_close(e[:,:,0],e[:,:,1])
    print('Exact 1-A, weighted panels, ties, class and source terms, polarization OK')


if __name__=='__main__':
    test()
