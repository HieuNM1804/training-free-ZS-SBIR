"""Audit both marginals and the paired effects at the readout. No scoring on CPU."""
from pathlib import Path
from hashlib import sha256
import numpy as np

p = Path(__file__).resolve()
d = p.parents[2]/'docs/results/ext1-pair-replay'
ref = np.load(d/'role_posnull.npz')
base = np.column_stack((ref['a'][0, 0], ref['extra'][0]))
n = np.column_stack((ref['a'][0, 1], ref['a'][0, 1, :, :2]))
W = np.vstack([np.ones(25), np.random.default_rng(42).multinomial(25, np.full(25, .04), 5000)])


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def effect(name, a):
    delta = 100*(W@a)/(W@n)
    ci = np.vstack([delta[0], np.quantile(delta[1:], [.025, .975], axis=0)]).T
    print(name, ' '.join('%.5f [%.5f,%.5f]' % tuple(x) for x in ci), (a > 0).sum(0))


def features(name):
    path = d/(name+'.npz')
    f = np.load(path)
    for k in ('ck', 'sk', 'ph', 'ev'):
        assert f[k] == ref[k], k
    for k, key in [('code',name),('body','role_writebind'),('re','role_reindex'),('rad','radial')]:
        assert f[k] == sha(p.with_name(key+'.py')), k
    for k, file in [('freeze',p.parents[1]/'ext1_visual_error_audit/mvp/freeze.py'),
                    ('fixed',p.parents[2]/'tf_sbir/static_patch_read.py')]:
        assert f[k] == sha(file), k
    np.testing.assert_array_equal(f['n'], n[:, 0])
    assert f['err'].max() < 1e-6
    assert f['errs'].shape == (2, 7)
    assert np.all(f['errs'] < [1.e-3, 1.e-10, 1.e-10, 1.e-9, 1.e-6, 1.e-6, 1.e-6])
    assert f['stats'].shape == (2, 3, 5) and f['means'].shape == (2, 5)
    assert np.isfinite(f['stats']).all() and np.isfinite(f['means']).all()
    a = f['sums']
    assert a.shape == (len(f['modes']), 25, 5) and (a >= 0).all() and (a <= n+1e-6).all()
    print(name, f['gpu'], sha(path), f['err'].max())
    print('errors', f['errs'].max(0))
    return f


def table(f):
    print('MI, original self mass, null self mass, final TV, relative V change (mean per head)')
    print('sketch, photo mean', np.round(f['means'], 6))
    print('p10 p50 p90', np.round(f['stats'],6))


def show(rows):
    print('routing / value | mAP P100 source mAP200 P200')
    for k in sorted(rows):
        print(k, np.round(100*rows[k].sum(0)/n.sum(0), 6))
    low, val, key, high = [rows[k] for k in ('00','01','10','11')]
    v = .5*((val-low)+(high-key))
    a = .5*((key-low)+(high-val))
    np.testing.assert_allclose(v+a, high-low, atol=1e-10)
    np.testing.assert_allclose(v-a, val-key, atol=1e-10)
    effect('restore full', high-low)
    effect('value', v)
    effect('routing', a)
    effect('value minus routing', val-key)
    effect('interaction', high+low-val-key)
    effect('value last', high-key)
    effect('routing last', high-val)


def main():
    f, other = [features(key) for key in ('role_writebind', 'role_writebind_paths')]
    assert f['modes'].tolist() == ['00','11'] and other['modes'].tolist() == ['01','10']
    for k in ('stats','means','errs'):
        np.testing.assert_allclose(f[k],other[k],rtol=1e-5,atol=1e-7)
    for k in ('freeze','fixed'):
        assert f[k] == other[k]
    rows = {k:a for g in [f,other] for k,a in zip(g['modes'],g['sums'])}
    np.testing.assert_allclose(rows['11'], base, atol=2e-5, rtol=1e-7)
    table(f)
    show(rows)


if __name__ == '__main__':
    main()
