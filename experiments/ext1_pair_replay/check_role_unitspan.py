"""The dual bound holds for every point in the ball, including degenerate inputs."""
from .role_unitspan import t,ball,project


def test():
    t.set_num_threads(1)
    g = t.Generator().manual_seed(42)
    rand = lambda *s:t.randn(s,dtype=t.double,generator=g)
    a = rand(15,7)*5
    a[0] = 0
    a[1] = a[1]/a[1].norm()/2
    eye = t.ones(7,dtype=t.double)
    x,l = ball(a,eye)
    t.testing.assert_close(x,a/a.norm(dim=1,keepdim=True).clamp_min(1))
    assert l[:2].max()==0 and (l[2:]>0).all()
    for power in (0,5,10):
        s2 = t.logspace(-power,0,7,dtype=t.double)
        x,l = ball(a,s2)
        assert x.norm(dim=1).max()<=1+1.e-10 and l.min()>=0
        t.testing.assert_close((l+s2)*x,a*s2)
        q = rand(50,15,7)
        q = q/q.norm(dim=2,keepdim=True).clamp_min(1)
        e = lambda v:((v-a).square()*s2).sum(2)
        t.testing.assert_close(e(q)-e(x[None]),((q-x).square()*(s2+l)).sum(2)+l.T*(1-q.square().sum(2)))
        assert (e(q)-e(x[None])).min()>-1.e-9
    xx,yy = rand(23,7),rand(23,7)
    bound,naive,stats,errors = project(a,xx,yy,rand(23).softmax(0))
    assert errors.max()<1.e-10 and t.isfinite(bound).all() and t.isfinite(naive).all()
    assert (stats[:,3]-stats[:,2]).min()>=-1.e-10
    print('Unit ball dual certificate, zero, interior, boundary and ill-conditioned toys OK')


if __name__=='__main__':
    test()
