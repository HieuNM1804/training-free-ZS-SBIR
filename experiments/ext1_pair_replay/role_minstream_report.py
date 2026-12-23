from .role_gaprun_report import np,p,d,sha,summary
from .role_tailpeak_report import data

def report():
    r=np.load(d/'native_support.npz')
    for i,k in enumerate('BN'):
        s='role_'+k.lower()+'minstream';z=np.load(d/(s+'.npz'));u=np.load(d/('role_'+k.lower()+'tailword.npz'))
        assert z['ref']==u['ref']==sha(d/'native_support.npz') and z['code']==sha(p.with_name('role_bminstream.py'))
        assert z['ev']==r['ev'] and z['ck']==r['ck'] and z['caller']==sha(p.with_name(s+'.py')) and z['dev']==str(i)
        a=z['a'].astype(float);h=z['h'];assert a.shape==(3,14179,2) and h.shape==(14179,33)
        assert np.isfinite(a).all() and np.isfinite(h).all() and h.min()>=0 and z['err']<.002
        if i==0:
            orig=np.load(d/'role_bminaddr.npz');assert orig['code']==sha(p.with_name('role_bminaddr.py'))
            for name in ['a','h']:np.testing.assert_array_equal(z[name],orig[name])
        np.testing.assert_array_equal(a[0],r[k][:,:2]);y,_,q,ids,_,_=data(k,True);I=u['idx']
        np.testing.assert_array_equal(I[:,:2],q)
        print(k,z['gpu'],z['err'],'AP P100',100*a.mean(1))
        gain=a[1,:,0]-a[0,:,0];summary(y,'min',gain);summary(y,'min minus sham',a[1,:,0]-a[2,:,0]);summary(y,'sham',a[2,:,0]-a[0,:,0]);summary(y,'oracle',np.maximum(gain,0))
        ix,j=np.nonzero(I==ids[y,None]);mask=(j>=10)&(j<=31);ix=ix[mask];j=j[mask]
        diff=h[ix,j]-(h[ix,j-1]+h[ix,j+1])/2
        print('log drop true vs neighbors',h[ix,j].mean(),(h[ix,j]-diff).mean())
        summary(y[ix],'difference centinats',diff);summary(y[ix],'subset AP',gain[ix])
if __name__=='__main__':report()
