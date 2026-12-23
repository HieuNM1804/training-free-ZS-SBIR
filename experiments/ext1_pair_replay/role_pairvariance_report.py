"""Check the predefined moment decomposition, effects on the full rankings and trace."""
from .role_writebind_report import d, p, sha, n, base, effect, np
from .role_displace_report import read as reference


def read(name, mode):
    path = d/(name+'.npz')
    f = np.load(path)
    old = np.load(d/'role_displace_ind.npz')
    for key in ('ck', 'sk', 'ph', 'ev', 'fs', 're', 'rad'):
        assert f[key] == old[key], key
    for k, stem in [('code',name), ('body','role_pairvariance'), ('move','role_displace')]:
        assert f[k] == sha(p.with_name(stem+'.py')), k
    np.testing.assert_array_equal(f['n'],n[:,0])
    assert f['mode']==mode and f['err']<1.e-6
    assert f['errs'].shape==(2,3) and np.all(f['errs']<[1.e-10,1.e-5,1.e-5])
    assert f['fraction'].shape==(2,) and np.all((f['fraction']>=0)&(f['fraction']<=1))
    a = f['sums']
    assert a.shape==base.shape and np.all((a>=0)&(a<=n+1.e-6))
    print(mode,f['gpu'],sha(path),'err',f['err'],f['errs'].max(0))
    return a,f['fraction']


def main():
    full = reference('role_displace_ind','independent')
    net,fr = read('role_pairvariance','net')
    dev,other = read('role_pairvariance_dev','deviation')
    np.testing.assert_allclose(fr,other,atol=1.e-7,rtol=0)
    print('fraction of trace (photo and sketch)',fr)
    print('mAP P100 source mAP200 P200')
    for name,a in [('R',base), ('independent',full), ('net',net), ('deviation',dev)]:
        print(name,np.round(100*a.sum(0)/n.sum(0),6))
    for key,a in [('full - net', full-net), ('dev - net',dev-net),
                  ('full - dev',full-dev), ('net - R',net-base), ('dev - R',dev-base)]:
        effect(key,a)


if __name__ == '__main__':
    main()
