"""Compare concept replay and end-to-end ranking on frozen original gallery photos."""
from .role_readspread_report import np,d,p,sha,W,ci
from .role_contrast_report import effect


def read(name,idx):
    path = d/(name+'.npz')
    f = np.load(path)
    ns = np.load(d/'native_support.npz')
    r = np.load(d/'role_metricshift.npz')
    assert f['code']==sha(p.with_name(name+'.py'))
    assert f['body']==sha(p.with_name('role_b1inverse.py'))
    for k,stem in [('us','role_unitspan'),('pv','paired_rivals'),('ec','role_energyclamp'),('nt','native_ties')]:
        assert f[k]==sha(p.with_name(stem+'.py'))
    assert f['cache']==ns['cache'] and f['ref']==sha(d/'native_support.npz')==r['ref']
    assert f['ck']==ns['ck'] and f['evaluator']==ns['ev']==r['ev']
    np.testing.assert_array_equal(f['g'],ns['g'])
    np.testing.assert_array_equal(f['src'],ns['s'])
    tags = [['B1','unit'],['unit_free','direct']][idx]
    np.testing.assert_array_equal(f['tags'],tags)
    assert f['repro']<1.e-6 and f['err'].max()<1.e-6 and f['check'].max()<1.e-8
    assert f['sums'].shape==(2,25,4) and f['stats'].shape==(2,2,25,4)
    assert np.isfinite(f['stats']).all() and f['ap'].shape==(2,14179)
    assert f['active']==(f['norm']>1).sum()
    n = r['n']
    y = f['g'][f['src']]
    for j,tag in enumerate(tags):
        np.testing.assert_allclose(f['sums'][j,:,0],np.bincount(y,f['ap'][j]),atol=.0001,rtol=0)
    if not idx:
        np.testing.assert_array_equal(f['ap'][0],ns['B'][:,0])
        np.testing.assert_allclose(f['sums'][0],r['sums'][0],atol=1.e-7,rtol=0)
    print(name,sha(path),f['gpu'],'errors',f['check'].max(),f['err'].max(),f['repro'],'active',f['active'])
    print('free norm',np.quantile(f['norm'],[0,.5,1]),'condition',f['spec'][0]/f['spec'][-1])
    print('F then T. logit rms, top1, KL, weighted pair agreement. mAP P100 mAP200 P200')
    for i,tag in enumerate(tags):
        print(tag,(f['stats'][i].sum(1)/n.sum()).round(6),(100*f['sums'][i].sum(0)/n.sum()).round(6))
    return f['sums'],f['stats'],f['ap'],n


def main():
    a,x,aa,n = read('role_b1inverse',0)
    b,y,ab,k = read('role_b1inverse_ctrl',1)
    np.testing.assert_array_equal(n,k)
    for j,tag in enumerate(['F','T']):
        for l,key in enumerate(['rms','top1','KL','pair']):
            v = x[1,j,:,l]-x[0,j,:,l]
            rate = (W@v)/(W@n)
            print('unit-B1',tag,key,'%.6f [%.6f,%.6f]'%(rate[0],*np.quantile(rate[1:],[.025,.975])),(v>0).sum())
    r = np.load(d/'role_metricshift.npz')
    effect('unit-B1',a[1]-a[0],n)
    effect('unit-free',a[1]-b[0],n)
    effect('unit-direct',a[1]-b[1],n)
    for j in [1,2,5]:
        effect('unit-'+r['tags'][j],a[1]-r['sums'][j],n)
    print('better / worse / equal AP',[(aa[1]>aa[0]).sum(),(aa[1]<aa[0]).sum(),(aa[1]==aa[0]).sum()])


if __name__=='__main__':
    main()
