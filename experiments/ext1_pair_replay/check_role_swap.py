"""Explicit KL of every transposition and projection test, including ties."""
from .role_b1swap import t,features,audit,normalize


def test():
    t.set_num_threads(1)
    rng = t.Generator().manual_seed(42)
    x = t.randn(19,13,generator=rng,dtype=t.double)
    x[0] = 0.
    x[1,2] = x[1,3]
    n = x.size(1)
    pairs = t.triu_indices(n,n,1)
    p = x.softmax(1)
    v,u,h,err = features(x,pairs)
    assert err.max()<1.e-11 and audit(x,pairs).max()<1.e-11
    manual = []
    for i,j in pairs.T.tolist():
        other = p.clone()
        other[:,[i,j]] = p[:,[j,i]]
        kl = (p*(p.log()-other.log())).sum(1)
        manual.append(kl.clamp_min(0).sqrt()*(p[:,i]-p[:,j]).sign())
    t.testing.assert_close(v,normalize(t.stack(manual,1),dim=1),rtol=0,atol=1.e-10)
    assert not v[0].any() and not u[0].any()
    t.testing.assert_close(features(x+5,pairs)[0],v)
    z = features(x[:,t.randperm(n,generator=rng)],pairs)[0]
    t.testing.assert_close(z@z.T,v@v.T)
    assert (1-u[2:].square().sum(1)).min()>1.e-5
    print('KL of exchanged names, orthogonal projection, ties, shift and permutation checks OK')


if __name__=='__main__':
    test()
