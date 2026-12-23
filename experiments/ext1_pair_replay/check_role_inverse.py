"""Proof checks for AP-crossing charges and constrained B1 query construction."""
from .role_b1inverse import inverse,audit,t,normalize
from .role_crossmass import charges,near,row,np


def test():
    t.set_num_threads(1)
    gen = t.Generator().manual_seed(42)
    rand = lambda *s:t.randn(s,dtype=t.double,generator=gen)
    F = rand(16,7)
    v = rand(20,7)
    v[:5] = normalize(v[:5],dim=1)/2
    a = 100*(v@F.T)
    q,free,s,l,e = inverse(F,a)
    t.testing.assert_close(free,v)
    t.testing.assert_close(q[:5],v[:5])
    assert e.max()<1.e-8 and (l>0).any() and (l==0).any()
    t.testing.assert_close(l>0,v.norm(dim=1)>1)
    shifted = inverse(F+rand(1,7),a+rand(20,1))
    t.testing.assert_close(q,shifted[0])
    pr = (a/100).softmax(1)
    ident = audit(a,a,pr)
    for j,target in enumerate([0.,1.,0.,1.]):
        t.testing.assert_close(ident[:,j],t.full_like(ident[:,j],target))
    t.testing.assert_close(audit(a,-a,pr)[:,3],t.zeros_like(ident[:,0]))
    rng = np.random.default_rng(42)
    for n in [12,30]:
        group = np.arange(n)%3
        groups = [np.flatnonzero(group==j) for j in range(3)]
        q,_ = np.linalg.qr(rng.normal(size=(9,5)))
        P = q@q.T
        for _ in range(12):
            a = rng.random(9)
            b = rng.random((n,9))
            z,h,d = b@a,b@(P@a),b@(P.diagonal()*a)
            orders = [np.argsort(-x) for x in (z,h)]
            ok = group==1
            result,e = row(orders,z,h,d,h>z,groups,ok)
            assert e<1.e-10 and len(result)==22 and np.all(z>=d-1.e-10)
            charges1,ap = charges(orders,ok)
            manual = np.zeros(n)
            ranks = np.stack([np.argsort(o) for o in orders])
            for j in range(ok.sum()):
                r,s = [np.sort(x[ok])[j]+1 for x in ranks]
                for i in np.flatnonzero(~ok):
                    manual[i] += (j+1)*(int(ranks[1,i]<s-1)-int(ranks[0,i]<r-1))/(ok.sum()*r*s)
            np.testing.assert_allclose(charges1,manual,atol=1.e-12)
            for g in groups:
                ids = g[np.argsort(z[g])]
                for i,j in zip(ids,near(ids,z)):
                    assert i!=j and j==min(set(ids)-{i},key=lambda k:abs(np.log(z[k]/z[i])))
    print('B1 decoder shift, sphere, pair ranks, crossing charges and matched neighbors OK')


if __name__=='__main__':
    test()
