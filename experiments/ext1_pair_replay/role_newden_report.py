from .role_gaprun_report import np,p,sha,d,summary

def report():
    r=np.load(d/'native_support.npz');y=r['g'][r['s']];g=(np.unique(y)[:,None]==y)*1.
    h=np.random.default_rng(42).integers(25,size=(5000,25))
    for j,k in enumerate('bn'):
        a=np.load(d/('role_'+k+'newden.npz'));m=a['a']
        assert a['code']==sha(p.with_name('role_bnewden.py')) and a['dev']==str(j)
        assert a['ref']==sha(d/'native_support.npz') and a['ev']==r['ev'] and a['ck']==r['ck']
        print(k,a['gpu']);assert m.shape==(14179,10) and np.isfinite(m).all()
        ref=np.load(d/('role_'+k+'renew.npz'))['a']
        np.testing.assert_array_equal(m[:,6:],ref[:,13:]);np.testing.assert_allclose(m[:,:2],ref[:,9:11],atol=1e-9)
        assert (m>=0).all() and (m[:,2:6]<=np.tile(m[:,:2],(1,2))+1e-9).all()
        for i,name in [(2,'mean'),(4,'median')]:
            C=g@m[:,:2];A=g@m[:,i:i+2]
            v=np.vstack((A.sum(0)/C.sum(0),A[h].sum(1)/C[h].sum(1)))
            for l,key in enumerate(['lose fixed','restore new']):
                print(name,key,'percent',np.round(100*np.array([v[0,l],*np.quantile(v[1:,l],[.025,.975])]),4))
                summary(y,key,m[:,i+l])
            summary(y,'net on changed pairs only',m[:,i+1]-m[:,i])
if __name__=='__main__':report()
