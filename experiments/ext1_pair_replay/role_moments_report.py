"""Verify the joint probe MVP and prior-stratified permutation control."""
from .role_readspread_report import np,p,d,sha,ci,W


def read(name,flag,n):
    path = d/(name+'.npz')
    f = np.load(path)
    old = np.load(d/'role_span.npz')
    for k in ('src','g','rm','nt','ck','cache','ref','gpu'):
        np.testing.assert_array_equal(f[k],old[k])
    assert f['control']==flag and f['seed']==42
    assert f['code']==sha(p.with_name(name+'.py'))
    assert f['body']==sha(p.with_name('role_moments.py'))
    assert f['ev']==np.load(d/'role_metricshift.npz')['ev']
    assert f['re']==sha(p.with_name('role_reindex.py'))
    assert f['e'].max()<1.e-8 and f['checks'].max()<2.e-6 and f['err']<1.e-6
    assert f['spec'].shape==(1024,) and f['spec'].min()>33121*np.finfo('float64').eps*f['spec'].max()
    assert f['angle'].shape==(512,) and 0<f['angle'].min()<f['angle'].max()<1
    print(name,sha(path),f['gpu'],'check',f['checks'].max(0),f['e'],f['err'])
    print('singular values upper/lower',f['spec'][[0,-1]],'principal cosines',
          np.quantile(f['angle'],[0,.5,1]),'oblique norm',round(1/f['angle'].min(),5))
    s = f['sums']
    limits = f['limits']
    assert s.shape==(25,5) and np.all((s>=0)&(s<=n+1.e-5))
    assert np.all(s[:,0]>=limits[:,0]-1.e-6*n[:,0]) and np.all(s[:,0]<=limits[:,1]+1.e-6*n[:,0])
    print('mAP tie interval',np.round(100*limits.sum(0)/14179,6))
    assert f['ratio'].shape==(31279,) and np.isfinite(f['ratio']).all()
    for i,part in enumerate(np.split(f['ratio'].astype(float),[14179])):
        np.testing.assert_allclose(part.mean(),f['mass'][i,1],rtol=1.e-6)
        assert np.all((part>=0)&(part<=1+1.e-6))
        print('retained mean and quartiles',i,round(100*part.mean(),6),
              np.round(100*np.quantile(part,[.25,.5,.75]),6))
    return s


def compare(name,a,n):
    v = 100*(W@a)/(W@n)
    print(name,' '.join('%.5f [%.5f,%.5f]'%(row[0],*np.quantile(row[1:],[.025,.975])) for row in v.T),
          (a>0).sum(0))


def main():
    r = np.load(d/'role_metricshift.npz')
    b = np.load(d/'role_bridge.npz')
    assert r['code']==sha(p.with_name('role_metricshift.py')) and b['code']==sha(p.with_name('role_bridge.py'))
    np.testing.assert_array_equal(r['tags'],['B1','W0','product','U','h','z'])
    src = b['a'][0,0,1,1]
    np.testing.assert_allclose(src[0,:,:2],r['sums'][5,:,:2],rtol=1.e-6)
    n = np.stack([r['n'],r['n'],src[1,:,2],r['n'],r['n']],1)
    np.testing.assert_allclose(n[:,2],100.)
    z = np.insert(r['sums'][5],2,src[0,:,2],axis=1)
    a = read('role_moments',False,n)
    c = read('role_moments_random',True,n)
    print('mAP P100 source mAP200 P200')
    for key,x in [('z',z),('paired',a),('control',c)]:
        print(key,(100*x.sum(0)/n.sum(0)).round(6))
    compare('paired-z',a-z,n)
    compare('paired-control',a-c,n)
    for j in [0,2]:
        compare('paired-'+r['tags'][j],a[:,[0,1,3,4]]-r['sums'][j],n[:,[0,1,3,4]])


if __name__=='__main__':
    main()
