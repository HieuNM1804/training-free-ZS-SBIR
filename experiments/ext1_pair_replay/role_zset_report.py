"""Paired analysis of the prespecified containment test and alternative explanations."""
from .role_contrast_report import p,d,np,sha,effect


def read(name):
    f=np.load(d/(name+'.npz'))
    b=np.load(d/'role_zwinner.npz')
    for k in ('g','src','rm','nt','ev','ck','seed','cache','ref','gpu'):
        np.testing.assert_array_equal(f[k],b[k])
    for k,stem in [('body','role_zset'),('code',name),('ec','role_energyclamp')]:
        assert f[k]==sha(p.with_name(stem+'.py'))
    assert f['err'].max()<1.e-6
    y=f['g'][f['src']]
    n=np.bincount(y)
    assert f['ap'].shape==(2,14179,2) and f['sums'].shape==(2,25,4)
    assert np.all((f['sums']>=0)&(f['sums']<=n[None,:,None]+1.e-6))
    check=np.stack([[a[y==k].astype(float).sum(0) for k in range(25)] for a in f['ap']])
    np.testing.assert_allclose(check,f['sums'][:,:,[0,2]],rtol=0,atol=.0001)
    print(name,sha(d/(name+'.npz')),f['gpu'],f['err'])
    if name.endswith('ctrl'):
        assert f['mismatch']<1.e-6
        print('matched D2 error and alpha quantiles',f['mismatch'],f['alpha'])
    return f


def main():
    a,b=[read(k) for k in ['role_zset','role_zset_ctrl']]
    ref=np.load(d/'role_metricshift.npz')
    y=a['g'][a['src']]
    n=np.bincount(y)
    np.testing.assert_array_equal(n,ref['n'])
    assert ref['ref']==a['ref'] and ref['rm']==a['rm'] and ref['ev']==a['ev']
    v={str(k):z for f in (ref,a,b) for k,z in zip(f['tags'],f['sums'])}
    print('mAP@all P100 AP200 P200')
    for k in v:
        print(k,(100*v[k].sum(0)/len(y)).round(6))
    for key in ['B1','W0','product','z','photo','uniform','power']:
        effect('sketch minus '+key,v['sketch']-v[key],n)
    effect('power minus z',v['power']-v['z'],n)
    effect('photo minus z',v['photo']-v['z'],n)
    effect('uniform minus z',v['uniform']-v['z'],n)
    print('class index, queries, full, @200, full diff z, full diff power')
    for k in range(25):
        print(k,n[k],(100*np.array([*v['sketch'][k,[0,2]],
            v['sketch'][k,0]-v['z'][k,0],v['sketch'][k,0]-v['power'][k,0]])/n[k]).round(5))


if __name__=='__main__':
    main()
