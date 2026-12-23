"""Do the other terms agree with the current leading word after removing the image direction?"""
from .role_readspread_report import p,d,sha,np,W


def read():
    f=np.load(d/'role_zsupport.npz')
    prev=np.load(d/'role_zwinner.npz')
    for k in ('g','src','ref','cache','ck','rm','ev','nt','gpu','seed'):
        np.testing.assert_array_equal(f[k],prev[k])
    assert f['code']==sha(p.with_name('role_zsupport.py')) and f['err']<1.e-6
    assert f['sums'].shape==(25,2,2,5,37)
    np.testing.assert_array_equal(f['ap'],prev['baseline'][:,0])
    np.testing.assert_allclose(f['totals'][:,0],1-f['ap'],rtol=0,atol=3.e-7)
    np.testing.assert_allclose(f['totals'][:,1],1,rtol=0,atol=1.e-11)
    y=f['g'][f['src']]
    n=np.bincount(f['g'])
    den=np.stack([np.bincount(y,a) for a in f['totals'].T],1)
    v=f['sums']
    np.testing.assert_allclose(f['counts']/n[:,None,None],v[:,1,:,:,0],rtol=0,atol=1.e-8)
    assert np.all(v[:,:,:,0,0]<=den[:,:,None]+1.e-8)
    assert np.all(v[:,:,:,0,0]+1.e-8>=v[:,:,:,1,0]+v[:,:,:,3,0])
    assert np.all(abs(v[:,:,:,:,19:])<=v[:,:,:,:,0,None]+1.e-7)
    assert np.all(abs(v[:,:,:,1,1:7])<=1.e-10)
    return f,den


def intervals(s):
    z=W@s
    valid=z[:,0]>0
    assert valid.all()
    val=z[:,1:]/z[:,0,None]
    return np.vstack([val[:1],np.quantile(val[1:],[.025,.975],axis=0)]).T


def line(row):
    return '%.5f [%.5f,%.5f]'%tuple(row)


def main():
    f,den=read()
    print('sha',sha(d/'role_zsupport.npz'),f['gpu'],f['err'])
    for k in range(2):
        for j in range(2):
            for g,name in enumerate(f['groups']):
                m=f['sums'][:,k,j,g,:]
                n=f['counts'][:,j,g].sum()
                coverage=intervals(np.column_stack([den[:,k],100*m[:,0]]))[0]
                print(['loss','uniform'][k],['unrestricted','narrow'][j],name,n,'coverage',line(coverage))
                c=intervals(m)
                for i,key in enumerate(f['keys']):
                    if key=='match_log':
                        assert abs(c[i]).max()<1.e-14
                        continue
                    print(str(key),'mean',line(c[i]),'win%',line((1+c[i+18])*50),'classes+',sum(m[:,i+1]>0))
    for who,j,gs in [('photo',6,[0,1]),('sketch',0,[2])]:
        verdict=True
        for g in gs:
            for mode,narrow in [(0,0),(1,0),(0,1),(1,1)]:
                x=intervals(f['sums'][:,mode,narrow,g])[[j,j+18]]
                verdict &= bool((x[:,1 if mode==narrow==0 else 0]>0).all())
        print('H passed',who,verdict)


if __name__=='__main__':
    main()
