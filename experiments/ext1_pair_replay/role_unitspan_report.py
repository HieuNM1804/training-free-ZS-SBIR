"""Unit-ball distance certificate and its limited implications for retrieval."""
from .role_readspread_report import np,p,d,sha,ci
from .role_contrast_report import effect


def analyze(suffix,idx):
    name = 'role_unitspan'+suffix
    path = d/(name+'.npz')
    f = np.load(path)
    r = np.load(d/('role_span'+suffix+'.npz'))
    assert f['body']==sha(p.with_name('role_unitspan.py')) and f['sp']==r['body']
    assert f['code']==sha(p.with_name(name+'.py'))
    for k in ['src','g','idx','nt','rm','ref','ec','ck','gpu','cache']:
        np.testing.assert_array_equal(f[k],r[k])
    assert f['idx']==idx and f['err'].max()<1.e-6 and f['check'].max()<1.e-10
    np.testing.assert_allclose(f['norm'],r['trace'][:,2],atol=1.e-4,rtol=1.e-6)
    np.testing.assert_allclose(f['energy'][:3],r['totals'][[0,1,3]],rtol=1.e-9,atol=1.e-10)
    np.testing.assert_allclose(f['energy'][6],len(f['norm']),atol=1.e-6,rtol=0)
    assert f['active']==len(f['norm']) and f['ratios'].shape==(25,6)
    assert f['ratios'].min()>0 and np.isfinite(f['ratios']).all()
    assert (f['ratios'][:,1]>=f['ratios'][:,0]).all()
    y = f['g'][f['src']]
    n = np.bincount(y)
    a = f['sums']
    assert a.shape==(2,25,4)
    np.testing.assert_allclose(a[:,:,0],np.stack([np.bincount(y,v.astype(float)) for v in f['ap']]),atol=.0001,rtol=0)
    print(name,sha(path),f['gpu'],f['active'],'errors',f['check'].max(),f['err'].max())
    print('free/total ball/total rescale/total free/change ball/change free/ball [%]')
    print(np.round(f['avg']*100,6))
    ci('class averaged extra error over total pp',100*(f['ratios'][:,1]-f['ratios'][:,0]))
    tags = ('raw opposite','free','matched','unit ball','normalize free')
    values = [r['sums'][0],r['sums'][1],r['sums'][3],a[0],a[1]]
    print('mAP P100 mAP200 P200')
    for tag,s in zip(tags,values):
        print(tag,(100*s.sum(0)/len(y)).round(6))
    for j in [1,2,4,0]:
        effect('ball minus '+tags[j],a[0]-values[j],n)


if __name__=='__main__':
    analyze('',0)
    analyze('_photo',1)
