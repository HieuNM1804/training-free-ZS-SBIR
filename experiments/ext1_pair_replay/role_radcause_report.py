from .role_gaprun_report import np,p,d,sha,summary

def report():
    r=np.load(d/'native_support.npz');y=r['g'][r['s']];diff=[]
    for i,k in enumerate('bn'):
        tag='role_'+k+'radcause';a=np.load(d/(tag+'.npz'));b=np.load(d/('role_'+k+['radexact','radorder'][i]+'.npz'))
        assert a['code']==sha(p.with_name('role_bradcause.py')) and a['caller']==sha(p.with_name(tag+'.py'))
        assert a['ck']==r['ck'] and a['ref']==b['ref']==sha(d/'native_support.npz') and a['ev']==r['ev'] and a['dev']==str(i)
        key='WN'[i];m=a[key];assert np.isfinite(m).all() and m.shape==(14179,6)
        np.testing.assert_array_equal(a[key+'s'],b[key+'s'])
        x,v,w,z,dp,dn=m.T;np.testing.assert_array_equal(x,r[key][:,0]);np.testing.assert_array_equal(z,b[key+'1both'][:,0])
        P=(v-x+z-w)/2;N=(w-x+z-v)/2;np.testing.assert_allclose(P+N,z-x,atol=1.e-12);diff.append(P-N)
        print(key,a['gpu'],100*m[:,:4].mean(0),'delta scores',dp.mean(),dn.mean())
        for name,val in [('positive',P),('negative',N),('pos minus neg',P-N),('both',z-x),('joint',z+x-v-w)]:summary(y,name,val)
    summary(y,'Z minus W imbalance',diff[1]-diff[0])
if __name__=='__main__':report()
