"""Small independent regressions for the constrained likelihood and invariance."""
from .role_b1interfere import t,measure,encode


def test():
    t.set_num_threads(1)
    gen = t.Generator().manual_seed(42)
    def sim(*shape):
        return t.randn(shape,dtype=t.double,generator=gen)
    n = 11
    y,v = sim(13,n),sim(13,n)
    v[0] = 7.
    v[1] = t.eye(n)[0]
    gain,r = measure(y,v)
    for k in range(len(y)):
        base = t.stack([t.ones_like(v[k]),v[k]],1)
        def fit(u):
            b = t.linalg.lstsq(u,y[k],driver='gelsd').solution
            return (y[k]-u@b).square().sum(),b[-1]
        start,_ = fit(base)
        for i,col in enumerate(t.eye(n,dtype=y.dtype)):
            end,b = fit(t.column_stack([base,col]))
            exact = t.where(b>0,1-end/start,t.zeros_like(end))
            t.testing.assert_close(r[k,i],exact,rtol=0,atol=1.e-12)
    t.testing.assert_close(gain[0],measure(y[:1])[0][0])
    t.testing.assert_close(gain,measure(y*3+sim(13,1)+sim(13,1)*v,v)[0])
    assert not measure(v,v)[0].any()
    g,err,peak = encode(sim(30,6),sim(2,n,6),t.randperm(n,generator=gen))
    assert err<1.e-8 and peak<1 and g['test'].shape==(30,n)
    print('Conditional likelihood checked against explicit fits and degenerate cases')


if __name__=='__main__':
    test()
