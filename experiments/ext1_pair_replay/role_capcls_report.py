from .role_gaprun_report import np,p,d,sha,summary

def report():
    r=np.load(d/'native_support.npz');y=r['g'][r['s']];prev=None
    for i,k in enumerate('bn'):
        stem='role_'+k+'capcls';a=np.load(d/(stem+'.npz'))
        assert a['code']==sha(p.with_name('role_bcapcls.py')) and a['caller']==sha(p.with_name(stem+'.py'))
        assert a['dev']==str(i) and a['ref']==sha(d/'native_support.npz') and a['ck']==r['ck'] and a['ev']==r['ev']
        m=a['a'].astype(float);h=a['h'];assert m.shape==(4,14179,2) and h.shape==(14179,3,5)
        assert np.isfinite(m).all() and np.isfinite(h).all() and a['err']<.002
        assert h[:,:,2].max()<1e-6 and h[:,:,4].max()<1e-5 and h[:,:,1].min()>-1e-10
        np.testing.assert_array_equal(m[0],r[k.upper()][:,:2]);np.testing.assert_array_equal(np.sort(a['perm']),np.arange(49))
        if i:np.testing.assert_allclose(h,prev,atol=1e-6)
        prev=h
        print(k,a['gpu'],a['err'],'on KL violation TV mass',h.mean(0),h.max(0))
        print('mAP P100',m.mean(1)*100)
        for j,key in enumerate(['cap','reverse','permuted'],1):
            summary(y,key,m[j,:,0]-m[0,:,0])
            if j>1:summary(y,'cap minus '+key,m[1,:,0]-m[j,:,0])
if __name__=='__main__':report()
