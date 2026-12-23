from .role_gaprun_report import np,p,sha,d,summary

def report():
    r=np.load(d/'native_support.npz');y=r['g'][r['s']];g=(np.unique(y)[:,None]==y)*1.
    h=np.random.default_rng(42).integers(25,size=(5000,25));rows=[]
    for j,k in enumerate('bn'):
        a=np.load(d/('role_'+k+'twopath.npz'));m=a['m'];z=a['a']
        assert a['code']==sha(p.with_name('role_btwopath.py')) and a['dev']==str(j)
        assert a['ref']==sha(d/'native_support.npz') and a['ev']==r['ev'] and a['ck']==r['ck']
        print(k,a['gpu']);assert z.shape==(14179,2,4,11) and np.isfinite(z).all()
        ref=np.load(d/'role_nrenew.npz')['a'];np.testing.assert_array_equal(m,ref[:,13:])
        assert (z>=0).all() and (z[:,:,:,1:]<=2*z[:,:,:,:1]).all()
        assert (z[:,:,:,0].reshape(-1,2).sum(-1)==256).all()
        rows.append(z.astype(float)/512)
    np.testing.assert_array_equal(rows[0][:,:,:,:2],rows[1][:,:,:,:2])
    loss=1-m[:,[0,0,2,2]].astype(float)
    mass=rows[0][:,:,:,0]*2*loss[:,None,:]
    truth=ref[:,[9,11,10,12]]
    print('costs',100*mass.mean(0),100*truth.mean(0))
    assert abs(mass.mean(0)-truth.mean(0)).max()<.001
    def stat(x):
        c=g@x;return np.vstack([c.sum(0),c[h].sum(1)])
    def ci(x):return np.round(100*np.array([x[0],*np.quantile(x[1:],[.025,.975])]),4)
    den=stat(mass.mean(1));print('order fixed persistentB new persistentZ')
    for k,a in zip('BZ',rows):
        for l,nm in enumerate(['W','final','G20','Q20','G21','Q21','G22','Q22','G23','Q23'],1):
            w=a[:,:,:,l].mean(1)*loss;rate=stat(w)/den
            print(k,nm,np.round(100*rate[0],3))
            if k=='Z' and nm in ['G22','Q22','W','G23']:
                print('rescue',ci(rate[:,2]),'sacrifice',ci(1-rate[:,0]))
                summary(y,'net',w[:,2]+w[:,0]-mass[:,:,0].mean(1))
if __name__=='__main__':report()
