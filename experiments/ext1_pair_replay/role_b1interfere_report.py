"""Replay conditional name tests. Report every branch and rounding sensitivity."""
from .role_readspread_report import d,p,sha,np
from .role_contrast_report import effect


def read(j,ref):
    stem = 'role_b1interfere'+('_ctrl' if j else '_resume')
    path = d/(stem+'.npz')
    f = np.load(path)
    for k in ('src','g','ck','ref','cache','nt','ec','inv','evaluator','gpu'):
        np.testing.assert_array_equal(f[k],ref[k])
    assert f['body']==sha(p.with_name('role_b1interfere.py'))
    assert f['code']==sha(p.with_name(stem+'.py'))
    assert f['part']==j and f['errors'].max()<1.e-6
    assert f['checks'][:,0].max()<1.e-8 and f['checks'][:,1].max()<1-1.e-8
    np.testing.assert_array_equal(np.sort(f['perm']),np.arange(601))
    a = f['values']
    assert a.shape==(4,14179,4) and ((a>=0)&(a<=1+1.e-6)).all()
    print(stem,sha(path),f['gpu'],'evaluator',f['errors'].max())
    return f


def main():
    ref = np.load(d/'role_b1channel_w.npz')
    a,b = [read(j,ref) for j in range(2)]
    print('max difference on sampled rows for double order vs evaluator implicit float conversion',a['cast_gap'])
    for k in ('names','diag','checks','perm'):
        np.testing.assert_array_equal(a[k],b[k])
    print('invariance max and largest fraction explained',a['checks'])
    print('mean confidence, entropy, centered norm, native top-1 agreement')
    for k,u in enumerate(['sketch','photo']):
        for name,row in zip(a['names'],a['diag'][k]):
            print(u,name,row.round(6))
    tags = list(a['tags'])+list(b['tags'])
    assert tags==['mvp','own','query','double','mean','shuffle','gallery','native']
    values = np.concatenate([a['values'],b['values']]).astype(float)
    flat = np.concatenate([a['zero'],b['zero']])
    empty = values[:,:,2]==0
    np.testing.assert_array_equal(empty,values[:,:,3]==0)
    np.testing.assert_array_equal(values[7,:,0],ref['ap'][1])
    y = ref['g'][ref['src']]
    n = np.bincount(y)
    all_sums = np.stack([np.column_stack([np.bincount(y,w) for w in row.T])
                         for row in np.concatenate([values,empty[:,:,None]],axis=2)])
    np.testing.assert_allclose(all_sums[7,:,:4],ref['sums'][1],rtol=0,atol=1.e-7)
    np.testing.assert_array_equal(all_sums[7,:,4],ref['empty'][1])
    print('mAP P100 mAP200 P200 empty and percent of scores rounded to half')
    for i,k in enumerate(tags):
        print(k,(100*values[i].mean(0)).round(6),int(empty[i].sum()),round(100.*flat[i]/(14179*17100),6))
    old = np.load(d/'role_metricshift.npz')
    np.testing.assert_array_equal(n,old['n'])
    assert list(old['tags'])==['B1','W0','product','U','h','z']
    print('mvp changes with paired class 95% intervals')
    for j in (0,2,5):
        print(old['tags'][j],(100*old['sums'][j].sum(0)/n.sum()).round(5))
        effect('vs '+old['tags'][j],all_sums[0,:,:4]-old['sums'][j],n)
    for j in [7,1,4,5]:
        effect('vs '+tags[j],all_sums[0]-all_sums[j],n)
    effect('query vs own',all_sums[2]-all_sums[1],n)
    effect('gallery vs own',all_sums[6]-all_sums[1],n)
    effect('query vs gallery',all_sums[2]-all_sums[6],n)
    effect('double vs float',all_sums[3]-all_sums[0],n)
    print('AP discrepancy abs median mean max',np.round(np.r_[np.median(abs(values[0,:,0]-values[3,:,0])),
          np.mean(abs(values[0,:,0]-values[3,:,0])),np.max(abs(values[0,:,0]-values[3,:,0]))],8))


if __name__=='__main__':
    main()
