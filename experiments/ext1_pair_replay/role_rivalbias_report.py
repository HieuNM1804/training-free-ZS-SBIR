"""Disjoint reference halves. Test transfer of relative rival preference to a withheld row."""
from .role_readspread_report import d,p,np,sha,W,ci


def split(a):
    n = len(a)
    b = a.sum(0)*(n-1)/(n*(n-2))
    shared = (b[None,:]+b[:,None]/(n-1))*(1-np.eye(n))
    r = a-shared
    np.testing.assert_allclose([r.sum(0),r.sum(1)],0,atol=1.e-10)
    return np.stack([shared,(r+r.T)/2,(r-r.T)/2])


def predict(a):
    # At i compare j vs k using only t distinct from i,j,k.
    n = len(a)
    y = np.zeros_like(a)
    for i in range(n):
        o = np.delete(np.arange(n),i)
        b = a[np.ix_(o,o)]
        np.fill_diagonal(b,0)
        u = b.sum(0)
        diff = u[:,None]-u[None,:]-b.T+b
        y[i,o] = diff.sum(1)/((n-1)*(n-3))
    return y


def test():
    gen = np.random.default_rng(42)
    n = 7
    b = gen.normal(size=n)
    b -= b.mean()
    g = (b[None,:]+b[:,None]/(n-1))*(1-np.eye(n))
    np.testing.assert_allclose(split(g)[0],g,atol=1.e-11)
    np.testing.assert_allclose(predict(g),g,atol=1.e-11)
    a = gen.normal(size=(n,n))
    y = predict(a)
    for i in range(n):
        aa = a.copy()
        aa[i] += 100
        np.testing.assert_allclose(y[i],predict(aa)[i])
        for j in range(n):
            if j==i: continue
            direct = sum(np.mean([a[t,j]-a[t,k] for t in range(n) if t not in (i,j,k)])
                         for k in range(n) if k!=i)/(n-1)
            np.testing.assert_allclose(direct,y[i,j],atol=1.e-11)


def summarize(pair):
    parts = [split(x) for x in pair]
    z = np.einsum('aij,bij->ab',*parts)
    total = (pair[0]*pair[1]).sum()
    np.testing.assert_allclose(z,np.diag(z.diagonal()),atol=1.e-10)
    np.testing.assert_allclose(z.trace(),total,atol=1.e-10)
    pred = np.stack([predict(pair[1]),predict(pair[0])])
    loss = ((pair-pred)**2).sum((0,2))
    ref = (pair**2).sum((0,2))
    ratio = 100*(1-(W@loss)/(W@ref))
    print('cross x10000 %.6f'%(total*1.e4/len(pair[0])),'shares G,S,A',np.round(100*z.diagonal()/total,5))
    print('prediction gain pct %.6f [%.6f,%.6f]'%(ratio[0],*np.quantile(ratio[1:],[.025,.975])),
          'wins',(ref>loss).sum())


def main():
    test()
    for suffix in ['_cls','_fixed','','_z']:
        path = d/('role_rivalorder'+suffix+'.npz')
        f = np.load(path)
        assert f['body']==sha(p.with_name('role_rivalorder.py'))
        print(f['mode'],sha(path))
        a = f['panel'][1]-f['panel'][0]
        assert a.shape==(4,25,25)
        a = a-(1-np.eye(25))*a.sum(-1,keepdims=True)/24
        np.testing.assert_allclose(a.sum(-1),0,atol=1.e-10)
        for i,seed in enumerate([42,43]):
            print(seed)
            summarize(a[2*i:2*i+2])


if __name__=='__main__':
    main()
