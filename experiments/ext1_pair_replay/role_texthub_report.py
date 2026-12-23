from .role_gaprun_report import np,p,sha,d,summary

def report():
    r=np.load(d/'native_support.npz');y=r['g'][r['s']]
    for j,k in enumerate('bn'):
        a=np.load(d/('role_'+k+'texthub.npz'));m=a['a'].astype(float);u=a['means'];h=a['H'];K=[601,32875][j]
        assert a['code']==sha(p.with_name('role_btexthub.py')) and a['dev']==str(j)
        assert a['ref']==sha(d/'native_support.npz') and a['ev']==r['ev'] and a['ck']==r['ck']
        print(k,a['gpu']);assert m.shape==(4,14179,2) and np.isfinite(m).all()
        np.testing.assert_array_equal(m[0],r['BN'[j]][:,:2]);np.testing.assert_array_equal(np.sort(a['perm']),np.arange(K))
        assert h.shape==(2,K) and u.shape==(4,K) and (h>=0).all()
        np.testing.assert_allclose(h.sum(1),K,atol=.002);np.testing.assert_allclose(u.sum(1),1.,atol=1e-6)
        print('native omit perm include',100*m.mean(1))
        print('corr H and sketch avg',np.corrcoef(h[0],u[0])[0,1], 'mean H for sketch',u@h[0])
        for x,b,key in [(1,0,'delta'),(1,2,'vsperm'),(1,3,'vsinclude'),(3,0,'include')]:summary(y,key,m[x,:,0]-m[b,:,0])
if __name__=='__main__':report()
