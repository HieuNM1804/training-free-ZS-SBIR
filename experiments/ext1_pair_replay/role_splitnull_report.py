from .role_gaprun_report import np,p,sha,d,summary

def report():
    r=np.load(d/'native_support.npz');y=r['g'][r['s']];diff=[]
    for j,k in enumerate('bn'):
        a=np.load(d/('role_'+k+'splitnull.npz'));m=a['a'].astype(float)
        assert a['code']==sha(p.with_name('role_bsplitnull.py')) and a['dev']==str(j)
        assert a['ref']==sha(d/'native_support.npz') and a['ev']==r['ev'] and a['ck']==r['ck']
        print(k,a['gpu'],a['gap']);assert m.shape==(4,14179,2) and np.isfinite(m).all() and a['err']<.001 and a['gap']<1.e-6
        ref=np.load(d/('role_'+k+'innov.npz'))['a'].astype(float)
        np.testing.assert_array_equal(m[:2],ref[:2]);print('baseline skip delta prior',100*m.mean(1))
        def interaction(x):return x[0,:,0]+x[1,:,0]-x[2,:,0]-x[3,:,0]
        delta=interaction(ref)-interaction(m);diff.append(delta)
        summary(y,'random interaction',interaction(m));summary(y,'real minus random',delta)
        for i in [2,3]:summary(y,str(i)+' real minus random',ref[i,:,0]-m[i,:,0])
    summary(y,'contrast Z-B',diff[1]-diff[0])
if __name__=='__main__':report()
