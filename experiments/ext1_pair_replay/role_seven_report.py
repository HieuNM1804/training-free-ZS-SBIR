from .role_gaprun_report import np,p,sha,d,summary

def partition(z):
    wrong=(np.arange(128)&2)>0
    mass=z[:,wrong].sum(1)
    shared=z[:,63]+z[:,127]
    vis=z[:,64:][:,wrong[:64]].sum(1)
    both=z[:,127]
    expected=shared*np.divide(vis,mass,out=np.zeros_like(vis),where=mass>0)
    return mass,shared,vis,both,expected

def report():
    r=np.load(d/'native_support.npz');y=r['g'][r['s']]
    zero=np.load(d.parent/'ext1-visual-error-audit/results/zero.npz')
    np.testing.assert_array_equal(zero['source_id'],r['s']);np.testing.assert_array_equal(zero['photo_class'],r['g'])
    g=(np.unique(y)[:,None]==y)*1.;h=np.random.default_rng(42).integers(25,size=(5000,25))
    def ratio(x,w):
        a=g@np.stack([x,w],1);v=a[h].sum(1)
        return np.round(100*np.array([x.sum()/w.sum(),*np.quantile(v[:,0]/v[:,1],[.025,.975])]),5)
    for j,k in enumerate('bn'):
        f=np.load(d/('role_'+k+'seven.npz'));m=f['a'];assert f['code']==sha(p.with_name('role_bseven.py'))
        assert f['ref']==sha(d/'native_support.npz') and f['ck']==r['ck'] and f['ev']==r['ev'] and f['dev']==str(j)
        assert m.shape==(14179,148) and np.isfinite(m).all() and (m>=0).all()
        old=np.load(d/('role_'+k+'timeanchor.npz'))['a']
        np.testing.assert_allclose(m[:,:64]+m[:,64:128],old[:,64:128],atol=1e-8,rtol=1e-10)
        np.testing.assert_array_equal(m[:,128:140],old[:,128:]);np.testing.assert_array_equal(m[:,140:142],zero['ap_p'])
        L,S,V,C,E=partition(m[:,:128]);np.testing.assert_allclose(L,1-r['BN'[j]][:,0],atol=1e-6)
        print(k,'visual wrong conditional on shared vs remaining',ratio(C,S),ratio(V-C,L-S))
        summary(y,'total seven',C)
        np.testing.assert_allclose(E,m[:,142],atol=1.e-9)
        np.testing.assert_allclose(C,m[:,146],atol=1.e-9)
        for col,label in enumerate(['query','negative class','positive photo','both'],142):
            assert np.all(m[:,col]<=np.minimum(S,V)+1e-9)
            summary(y,label+' excess',C-m[:,col]);print('conditional difference',ratio(C-m[:,col],S))
        print('singleton cells',int(m[:,147].sum()))
        print('shared rate minus within-query null',ratio(C-E,S))
if __name__=='__main__':report()
