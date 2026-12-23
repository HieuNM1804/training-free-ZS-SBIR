from .role_gaprun_report import np,p,sha,d,summary

def report():
    r=np.load(d/'native_support.npz');y=r['g'][r['s']];perms=[];effects=[]
    for j,k in enumerate('bn'):
        a=np.load(d/('role_'+k+'innov.npz'));m=a['a'].astype(float)
        assert a['code']==sha(p.with_name('role_binnov.py')) and a['dev']==str(j)
        assert a['ref']==sha(d/'native_support.npz') and a['ev']==r['ev'] and a['ck']==r['ck']
        print(k,a['gpu'],a['err']);assert m.shape==(5,14179,2) and np.isfinite(m).all() and a['err']<.001
        np.testing.assert_array_equal(m[0],r['BN'[j]][:,:2]);np.testing.assert_array_equal(m[1],np.load(d/('role_'+k+'tripcost.npz'))['a'][:,-2:])
        effect=m[0,:,0]+m[1,:,0]-m[2,:,0]-m[3,:,0]
        summary(y,'AP interaction',effect);effects.append(effect)
        summary(y,'joint versus pre',m[0,:,0]-m[1,:,0]);summary(y,'prior vs pre',m[3,:,0]-m[1,:,0])
        perms.append(a['perm']);np.testing.assert_array_equal(np.sort(perms[-1]),np.arange(768))
        print('native skip delta stale sham',100*m.mean(1))
        for a0,b0,key in [(2,0,'delta'),(2,1,'delta-skip'),(2,4,'delta-sham'),(3,0,'stale'),(4,0,'sham')]:summary(y,key,m[a0,:,0]-m[b0,:,0])
    summary(y,'difference Z-B',effects[1]-effects[0])
    np.testing.assert_array_equal(*perms)
if __name__=='__main__':report()
