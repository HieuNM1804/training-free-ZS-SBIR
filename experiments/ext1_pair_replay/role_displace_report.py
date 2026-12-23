"""Retrieval and agreement of maximal and independent pair controls. No tuning."""
from .role_writebind_report import d, p, sha, n, base, effect, W, np


def read(key,kind):
    path = d/(key+'.npz')
    f = np.load(path)
    ref = np.load(d/'role_posnull.npz')
    for k in ('sk','ph','ck','ev'):
        assert f[k] == ref[k]
    for k, name in [('code',key),('body','role_displace'),('re','role_reindex'),('rad','radial')]:
        assert f[k]==sha(p.with_name(name+'.py'))
    assert f['fs']==sha(p.parents[1]/'ext1_visual_error_audit/mvp/freeze.py')
    assert f['kind']==kind
    assert f['err']<1.e-6 and f['errs'].shape==(2,5)
    assert np.all(f['errs']<[1.e-4,1.e-4,1.e-10,1.e-4,1.e-4])
    np.testing.assert_array_equal(f['n'],n[:,0])
    a = f['sums']
    assert a.shape==base.shape and np.isfinite(a).all() and (a>=0).all() and (a<=n+1.e-6).all()
    print(kind,f['gpu'],sha(path), 'err',f['err'],f['errs'].max(0), 'mass photo/sketch',f['mass'])
    return a


def ap(key, a, b):
    x = 100*(W@(a-b))/(W@n[:,0])
    print(key,'%.5f [%.5f,%.5f]'%(x[0],*np.quantile(x[1:],[.025,.975])), (a>b).sum(),
          'median',round(100*np.median((a-b)/n[:,0]),5))


def main():
    both = read('role_displace','maximal')
    ind = read('role_displace_ind','independent')
    carrier = np.load(d/'role_carrier.npz')
    assert carrier['code']==sha(p.with_name('role_carrier.py'))
    np.testing.assert_allclose(carrier['a'][0,0],base[:,:3],rtol=1.e-6,atol=1.e-6)
    print('mAP P100 source mAP200 P200')
    for name,x in [('R',base),('independent',ind),('maximal',both)]:
        print(name,np.round(100*x.sum(0)/n.sum(0),6))
    effect('maximal - R',both-base)
    effect('independent - R',ind-base)
    effect('maximal - independent',both-ind)
    r = np.load(d/'radial.npz')
    y = r['y']
    np.testing.assert_array_equal(n[:,0],np.bincount(y))
    controls = {'R':base[:,0], 'D':carrier['a'][4,0,:,0],
                'CR':np.bincount(y,r['a'][2,:,0])}
    for name in ['zero','recorded']:
        z = np.load(d.parent/'ext1-visual-error-audit/results'/(name+'.npz'))
        np.testing.assert_array_equal(z['class_id'],y)
        controls[name] = np.bincount(y,z['ap_p'][:,0])
    for name,x in [('maximal',both),('independent',ind)]:
        for key, control in controls.items():
            ap(name+' - '+key,x[:,0],control)


if __name__=='__main__':
    main()
