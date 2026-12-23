from .role_gaprun_report import np,p,d,sha,summary

def report():
    r=np.load(d/'native_support.npz');y=r['g'][r['s']];diff=[]
    for i,k in enumerate('bn'):
        tag='role_'+k+'radround';a=np.load(d/(tag+'.npz'));b=np.load(d/('role_'+k+'radcause.npz'))
        assert a['code']==sha(p.with_name('role_bradround.py')) and a['caller']==sha(p.with_name(tag+'.py'))
        assert a['ck']==r['ck'] and a['ref']==b['ref']==sha(d/'native_support.npz') and a['ev']==r['ev'] and a['dev']==str(i)
        key='WN'[i];m=a[key].astype(float);assert np.isfinite(m).all() and m.shape==(14179,8)
        np.testing.assert_array_equal(a[key+'s'],b[key+'s']);x,z=m[:,:2].T
        np.testing.assert_array_equal(x,r[key][:,0]);np.testing.assert_array_equal(z,b[key][:,3]);diff.append([])
        for j in [2,5]:
            v,w,zz=m[:,j:j+3].T;np.testing.assert_array_equal(zz,z)
            P=(v-x+z-w)/2;N=(w-x+z-v)/2;np.testing.assert_allclose(P+N,z-x,atol=1.e-12);diff[i].append(P-N)
            print(key,a['gpu'],['shift','scale'][j==5])
            for name,val in [('positive',P),('negative',N),('pos minus neg',P-N)]:summary(y,name,val)
    for i in range(2):summary(y,'Z minus W imbalance '+str(i),diff[1][i]-diff[0][i])
if __name__=='__main__':report()
