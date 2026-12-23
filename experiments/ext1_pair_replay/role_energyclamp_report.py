"""Compare AP splits before and after clamping a single within-image coordinate."""
from .role_readspread_report import sha, p, d, np, matched, ci, W


def effect(tag, val, n):
    means = 100*(W@val)/(W@n)[:,None]
    q = np.vstack([means[0],np.quantile(means[1:],[.025,.975],axis=0)]).T
    print(tag,' '.join('%.5f [%.5f,%.5f]'%tuple(v) for v in q),(val>0).sum(0))


def analyze(name,ref,tag):
    path = d/(name+'.npz')
    f = np.load(path)
    r = np.load(d/'radial.npz')
    e = np.load(d/'content_measure.npz')
    rd = np.load(d/'role_readspread.npz')
    v = np.load(d/('role_visualdepth.npz' if tag=='R' else 'role_metricshift.npz'))
    for key,stem in [('code',name),('core','role_energyclamp'),('rad','radial'),('wb','role_writebind')]:
        assert f[key] == sha(p.with_name(stem+'.py'))
    if tag=='z':
        for key, stem in [('nt','native_ties'),('rm','refine_measure')]:
            assert f[key]==sha(p.with_name(stem+'.py'))
        assert f['ref']==sha(d/'native_support.npz') and f['checks'].max()<5.e-5
        assert v['tags'][-1]=='z'
    assert f['fs']==rd['fs'] and f['ck']==rd['ck']
    assert f['sk']==r['sketch']==rd['sk'] and f['ph']==r['photo']==rd['ph']
    assert f['ev']==r['evaluator']==v['ev'] and f['count']==0
    assert f['e'].max()<1.e-8 and f['err']<1.e-6
    rho, s, y = f['rho'], r['src'], r['y']
    n = np.bincount(y)
    np.testing.assert_array_equal(s,e['s'])
    np.testing.assert_array_equal(y,e['y'])
    np.testing.assert_array_equal(n,v['n'])
    np.testing.assert_allclose(rho,rd['x'][:,5],atol=3.e-8,rtol=0)
    out = f['x'].astype(float)
    assert out.shape==(14179,4) and np.isfinite(out).all() and (out>=0).all() and out.max()<=1.000001
    by = lambda a:np.stack([a[y==c].sum(0) for c in range(25)])
    base = v['sums'][-1]
    np.testing.assert_allclose(by(ref),base[:,:2],atol=5.e-5,rtol=0)
    print(tag, f['gpu'], sha(path), f['err'], f['e'], f['count'])
    if tag=='z':
        print('CLS errors',f['checks'])
    print('mAP P100 mAP200 P200')
    print('base',base.sum(0)*100/len(y),'clamp',out.mean(0)*100)
    effect('delta',by(out)-base,n)
    change = out[:,:2]-ref
    effect('positive AP only',by(change[:,:1].clip(min=0)),n)
    effect('negative AP only',by(change[:,:1].clip(max=0)),n)
    for mask in (rho<=.5,rho>.5):
        counts = np.bincount(y[mask],minlength=25)
        print('N, min per class',mask.sum(),counts.min())
        effect('delta subset',by(change*mask[:,None]),counts)
    pairs = (e['m']>1).sum(1)
    before = matched(rho[:,None],s,y,ref[:,0],pairs)
    after = matched(rho[:,None],s,y,out[:,0],pairs)
    for a,b in zip(before,after):
        ci('original high-low',a[:,0])
        ci('clamped high-low',b[:,0])
        ci('decrease', (a-b)[:,0])
        ci('decrease minus half baseline',(.5*a-b)[:,0])


def main():
    for key, tag, name in [(0,'R','role_energyclamp'),(1,'z','role_energyclamp_z')]:
        ref = np.load(d/'role_rgb_api.npz')['x'][key].astype(float)
        if key == 0:
            np.testing.assert_allclose(ref,np.load(d/'radial.npz')['a'][3,:,:2],atol=3.e-7,rtol=0)
        else:
            baseline = np.load(d/'refine_measure.npz')['x'][:,:2]
            np.testing.assert_allclose(ref,baseline,atol=2.e-5,rtol=0)
            ref = baseline.astype(float)
        analyze(name,ref,tag)
    np.testing.assert_array_equal(np.load(d/'role_energyclamp.npz')['rho'],
                                  np.load(d/'role_energyclamp_z.npz')['rho'])


if __name__ == '__main__':
    main()
