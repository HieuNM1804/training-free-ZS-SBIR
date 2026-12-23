"""Crossed design and weighted column-space identities on small tensors."""
from .role_semanticcross import aggregate,vectors
from .role_span import t,project,audit,encode


def test():
    t.set_num_threads(1)
    gen = t.Generator().manual_seed(42)
    rand = lambda *s:t.randn(s,dtype=t.double,generator=gen)
    x,y = rand(31,7),rand(31,7)
    mu = rand(31).softmax(0)
    work = project(x,y,mu)
    a,b,g,n,h,_ = work
    v,u = rand(17,7),rand(17,7)
    audit(work,mu,v)
    norm = lambda data: (data.square()*mu).sum(1)
    t.testing.assert_close(norm(v@a.T-u@b.T),norm(v@n.T)+norm((v@h.T-u)@b.T))
    t.testing.assert_close(encode(v*.01,b.float(),mu.float(),h),encode(v.float()*.01,(b+g).float(),mu.float()),
                           rtol=3.e-5,atol=1.e-6)
    alt = project(x+rand(1,7),y+rand(1,7),mu)
    for l,r in zip(work,alt):
        t.testing.assert_close(l,r)
    z = project(y@rand(7,7)+rand(1,7),y,mu)
    t.testing.assert_close(z[3],t.zeros_like(n))
    cl = t.arange(4).repeat_interleave(4)
    inv = t.arange(16).repeat_interleave(3)
    mask = (cl[inv][:,None]!=t.arange(4))
    a,b,c = [rand(4,len(inv),4)*mask for _ in range(3)]
    stacked = t.stack([a,a+b,a+c,a+b+c])
    q,stats = aggregate(stacked,inv,cl)
    v,h,plus,minus,inter,d,f = vectors(stacked,inv,cl)
    t.testing.assert_close(inter,t.zeros_like(inter))
    t.testing.assert_close(plus,v+h)
    t.testing.assert_close(minus,v-h)
    t.testing.assert_close(d,f)
    t.testing.assert_close(q[...,0,0],t.zeros_like(q[...,0,0]))
    t.testing.assert_close(stats[:,4],t.zeros_like(stats[:,4]))
    print('Role crossing, same-span recovery, Pythagorean bound and constant shifts OK')


if __name__=='__main__':
    test()
