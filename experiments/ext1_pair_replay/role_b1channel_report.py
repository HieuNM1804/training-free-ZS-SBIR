"""A source/decoder factorial audit. Compare endpoints to the frozen reruns."""
from .role_readspread_report import d,p,np,sha,W
from .role_contrast_report import effect


def read(name,role):
    path = d/(name+'.npz')
    f = np.load(path)
    r = np.load(d/'role_b1inverse.npz')
    for k in ('src','g','nt','pv','ec','ref','evaluator','ck','cache','gpu'):
        np.testing.assert_array_equal(f[k],r[k])
    assert f['role']==role and f['check']<1.e-10 and f['err'].max()<1.e-6
    assert f['code']==sha(p.with_name(name+'.py'))
    assert f['body']==sha(p.with_name('role_b1channel.py'))
    assert f['inv']==r['body']
    old = np.load(d/'role_metricshift.npz')
    prior = np.load(d/'native_support.npz')
    y = f['g'][f['src']]
    sums = f['sums']
    assert sums.shape==(2,25,4) and f['feat'].shape==(25,5)
    np.testing.assert_array_equal(f['ap'][role],prior[['B','W'][role]][:,0])
    np.testing.assert_allclose(sums[role],old['sums'][role],rtol=0,atol=1.e-7)
    np.testing.assert_allclose(sums[:,:,0],np.stack([np.bincount(y,v) for v in f['ap']]),atol=.0001,rtol=0)
    print(name,f['gpu'],sha(path),f['check'],f['err'].max())
    print('entropy B W, max B W, top1 agreed',f['feat'].sum(0)/len(y))
    print('mAP P100 mAP200 P200 and empty')
    for j,tag in enumerate(['B1','W0']):
        print(tag,(100*sums[j].sum(0)/len(y)).round(6),f['empty'][j].sum())
    return sums,f['feat'],np.bincount(y)


def main():
    (a,b),f,n = read('role_b1channel',0)
    (c,x),g,k = read('role_b1channel_w',1)
    np.testing.assert_array_equal(n,k)
    np.testing.assert_allclose(f,g,atol=1.e-8,rtol=0)
    effect('W0-B1',x-a,n)
    effect('decoder only',b-a,n)
    effect('source only',c-a,n)
    effect('mean decoder',(b-a+x-c)/2,n)
    effect('mean source',(c-a+x-b)/2,n)
    effect('mean decoder - mean source',b-c,n)
    effect('interaction',x-b-c+a,n)
    effect('B1 source vs W0 at W0 decoder',b-x,n)


if __name__=='__main__':
    main()
