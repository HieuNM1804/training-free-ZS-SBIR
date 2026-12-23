"""Projection, mean-coordinate equivalence, minimal rank conditions and exact tie bounds."""
from .role_moments import t,geometry,bound,np
from itertools import permutations


def test():
    t.set_num_threads(1)
    gen = t.Generator().manual_seed(42)
    rand = lambda *shape:t.randn(shape,generator=gen,dtype=t.double)
    n,dim = 31,5
    E = rand(2,n,dim)
    pri = rand(n).softmax(0)
    u = pri.sqrt()
    for perm in (t.arange(n),t.randperm(n,generator=gen)):
        q,F,r,s,a,e = geometry(E,pri,perm)
        assert e.max()<1.e-10
        x = rand(19,n).softmax(1)
        z = pri.min().sqrt()*x/u
        h = z@q
        centered = F-pri@F
        m = x@centered
        c = centered.T@(pri[:,None]*centered)
        t.testing.assert_close(h@h.T,pri.min()*(1+m@t.linalg.solve(c,m.T)))
        t.testing.assert_close((z-h@q.T)@(u[:,None]*F),t.zeros_like(m),atol=1.e-10,rtol=0)
        assert (h.norm(dim=1)<=z.norm(dim=1)+1.e-10).all()
        A = q[:,1:1+dim]
        B = t.linalg.qr(u[:,None]*centered[:,dim:])[0]
        oblique = B@t.linalg.solve(A.T@B,A.T)
        t.testing.assert_close(oblique@B,B)
        t.testing.assert_close(A.T@oblique,A.T)
        t.testing.assert_close(t.linalg.matrix_norm(oblique,2),1/a.min())
        t.testing.assert_close(q@q.T@B,B)
        t.testing.assert_close(A.T@q@q.T,A.T)
        t.testing.assert_close(q@q.T,q@q.T@q@q.T)
    s = t.tensor([[-1.,-.7,-.7,0.,.8,.8],[0.]*6])
    hit = t.tensor([[True,False,True,True,True,False],[False,True,False,True,False,True]])
    b = bound(s,hit).numpy()
    for k in range(len(hit)):
        values = []
        for o in permutations(range(6)):
            if any(s[k,i]<s[k,j] for i,j in zip(o,o[1:])):
                continue
            w = hit[k,list(o)].numpy()
            values.append((w.cumsum()/np.arange(1,7)*w).sum()/w.sum())
        np.testing.assert_allclose(b[k],[min(values),max(values)],atol=1.e-10,rtol=0)
    print('Joint moment kernel, both role probes, oblique gain, tie extremizers OK')


if __name__=='__main__':
    test()
