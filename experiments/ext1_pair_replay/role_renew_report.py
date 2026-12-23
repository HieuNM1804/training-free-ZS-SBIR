from .role_gaprun_report import read,np,p,sha,d,summary

def report():
    y,B,W,Z,_=read();r=np.load(d/'native_support.npz')
    ids=np.unique(y);g=(ids[:,None]==y)*1.
    h=np.random.default_rng(42).integers(25,size=(5000,25))
    for j,k in enumerate('bn'):
        a=np.load(d/('role_'+k+'renew.npz'));m=a['a'];X=[W,Z][j]
        assert a['code']==sha(p.with_name('role_brenew.py')) and a['dev']==str(j)
        assert a['ref']==sha(d/'native_support.npz') and a['ev']==r['ev'] and a['ck']==r['ck']
        print(k,a['gpu']);assert m.shape==(14179,17) and np.isfinite(m).all()
        for z,ix,it in [(B,13,1),(X,15,3)]:
            np.testing.assert_array_equal(m[:,ix:ix+2],z[:,:2]);np.testing.assert_allclose(m[:,it:it+2],z[:,5:7],atol=1e-10)
        np.testing.assert_allclose(m[:,1:3]-m[:,5:7]+m[:,7:9],m[:,3:5],atol=1e-10)
        np.testing.assert_allclose(m[:,9]-m[:,10]+m[:,11]-m[:,12],X[:,0]-B[:,0],atol=1e-6)
        print('means',m.mean(0))
        for ix,name in [(5,'corrected'),(7,'introduced')]:
            denom=m[:,1:3] if ix==5 else m[:,0,None]-m[:,1:3]
            A=g@m[:,ix:ix+2];C=g@denom
            v=np.vstack((A.sum(0)/C.sum(0),A[h].sum(1)/C[h].sum(1)))
            delta=v[:,0]-v[:,1]
            print(name,100*v[0],100*np.array([delta[0],*np.quantile(delta[1:],[.025,.975])]))
        for i,name in enumerate(['fixed','new','kept0','kept1']):summary(y,name,m[:,9+i])
        summary(y,'net transition',m[:,9]-m[:,10]);summary(y,'net kept',m[:,11]-m[:,12])
if __name__=='__main__':report()
