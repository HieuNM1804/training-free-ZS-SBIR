"""Recompute CIs for the two predeclared D4 controls. No seed selection."""
from pathlib import Path
from hashlib import sha256
import numpy as np

p = Path(__file__).resolve()
d = p.parents[2]/'docs/results/ext1-pair-replay'


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


ref = np.load(d/'role_posnull.npz')
pair = np.load(d/'role_addresspair.npz')
base = np.column_stack((ref['a'][0, 0], ref['extra'][0]))
n = np.column_stack((ref['a'][0, 1], ref['a'][0, 1, :, :2]))
W = np.vstack([np.ones(25), np.random.default_rng(42).multinomial(25, np.full(25, .04), 5000)])
print('mAP P100 source mAP200 P200')
print('OO', np.round(100*base.sum(0)/n.sum(0), 6))
opposing = []
for i, name in enumerate(['role_addressclass', 'role_addressclass43']):
    path = d/(name+'.npz')
    f = np.load(path)
    assert f['seed'] == 42+i and pair['modes'][3+i] == str(42+i)
    for k in ('ck', 'sk', 'ph', 'ev'):
        assert f[k] == ref[k]
    for k, stem in [('code', name), ('body', 'role_addressclass'), ('pair', 'role_addresspair'),
                    ('re', 'role_reindex'), ('rad', 'radial')]:
        assert f[k] == sha(p.with_name(stem+'.py'))
    np.testing.assert_array_equal(f['n'], n[:, 0])
    assert f['err'] < 1e-6 and f['stats'][:, 0].max() < 1e-10
    np.testing.assert_allclose(f['stats'], pair['stats'][4+2*i:6+2*i], rtol=1e-12, atol=1e-14)
    a = f['sums']
    assert a.shape == (25, 5) and (a >= 0).all() and (a <= n+1e-6).all()
    err = abs(a[:, 2].mean()-pair['a'][8+3*i, :, 0].mean()*100)
    assert err < .02
    print(name, f['gpu'], sha(path), 'err', f['err'], 'source pp', err)
    print('XX', np.round(100*a.sum(0)/n.sum(0), 6))
    delta = 100*(W@(a-base))/(W@n)
    ci = np.vstack([delta[0], np.quantile(delta[1:], [.025, .975], axis=0)]).T
    print('XX minus OO', ' '.join('%.5f [%.5f,%.5f]' % tuple(x) for x in ci), (a > base).sum(0))
    opposing.append((a[:, 2] > base[:, 2]) & (a[:, 0] < base[:, 0]))
print('source up, AP down by seed and intersection', [int(v.sum()) for v in opposing],
      int(np.logical_and(*opposing).sum()))
