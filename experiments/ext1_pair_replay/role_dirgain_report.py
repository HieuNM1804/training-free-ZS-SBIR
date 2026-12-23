from .role_gaprun_report import np,p,d,sha,summary

def report():
    r=np.load(d/'native_support.npz');y=r['g'][r['s']]
    for i,k in enumerate('bn'):
        tag='role_'+k+'dirgain';a=np.load(d/(tag+'.npz'));b=np.load(d/('role_'+k+'visvar.npz'))
        assert a['code']==sha(p.with_name('role_bdirgain.py')) and a['caller']==sha(p.with_name(tag+'.py'))
        assert a['ck']==r['ck'] and a['ref']==b['ref']==sha(d/'native_support.npz') and a['ev']==r['ev'] and a['dev']==str(i)
        for t in ('BW' if i==0 else 'N'):
            s=a[t+'s'];h=b['H'];assert np.isfinite(s).all() and s.min()>0
            if t!='W':np.testing.assert_allclose(s[0],np.array([h[:,0]/h[:,1],h[:,0]]),rtol=1e-7)
            x=np.stack([a[t+str(j)] for j in range(4)]).astype(float)
            np.testing.assert_array_equal(x[0],r[t][:,:2]);assert np.isfinite(x).all() and x.shape==(4,14179,2)
            print(t,a['gpu'],'mean AP P100',100*x.mean(1),'CV direction total',s.std(2)/s.mean(2))
            q=x[:,:,0];gain=q[1]-q[0]
            for name,val in [('direction',gain),('shuffled',q[2]-q[0]),('dir-shuf',q[1]-q[2]),('total',q[3]-q[0]),('dir-total',q[1]-q[3]),('oracle',np.maximum(gain,0))]:summary(y,name,val)
if __name__=='__main__':report()
