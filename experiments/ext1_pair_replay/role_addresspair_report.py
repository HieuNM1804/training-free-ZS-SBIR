"""Compare single-query wins with two-query assignments and a held-out column bias."""
from pathlib import Path
from hashlib import sha256
import numpy as np

p = Path(__file__).resolve()
d = p.parents[2] / 'docs/results/ext1-pair-replay'


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


file = d / 'role_addresspair.npz'
f = np.load(file)
base = np.load(d / 'role_posnull.npz')
for name in ('sk', 'ph', 'ck'):
    assert f[name] == base[name]
for k, stem in [('code', 'role_addresspair'), ('body', 'role_reindex'), ('rad', 'radial')]:
    assert f[k] == sha(p.with_name(stem + '.py'))
assert f['stats'].shape == (8, 2) and np.max(f['stats'][:, 0]) < 1e-10
np.testing.assert_array_equal(f['stats'][4::2, 1], f['stats'][5::2, 1])
assert f['modes'].tolist() == ['native', 'rank', 'shell', '42', '43']
a = f['a'].copy()
assert a.shape == (13, 25, 6) and np.isfinite(a).all()
assert np.min(a[:, :, :5]) >= 0 and np.max(a[:, :, :5]) <= 1
np.testing.assert_allclose(a[:, :, 0] + .5*a[:, :, 1] + a[:, :, 2], 1, atol=1e-10, rtol=0)
a[:, :, :5] *= 100
assert f['shifts'].shape == (5, 2) and np.abs(f['shifts'][0]).max() < 1e-5
assert np.all((f['shifts'][1:] > 0) & (f['shifts'][1:] < 2))
old = [base['a'][0, 0, :, 2]]
for stem in ('role_reindex', 'role_reindexshell'):
    r = np.load(d / (stem + '.npz'))
    for key in ('sk', 'ph', 'ck'):
        assert f[key] == r[key]
    old.extend(r['sums'][:, :, 2])
err = np.max(np.abs((a[:7, :, 0] - np.stack(old)).mean(1)))
pair = np.load(d / 'role_pairrecover.npz')
assert pair['tags'][0] == 'R' and pair['ck'] == f['ck']
reference = pair['x'][np.arange(25), np.arange(25), 0, 1].mean() * 100/4950
err2 = abs(a[0, :, 3].mean() - reference)
assert err < .02 and err2 < .02
print(f['gpu'], sha(file), 'max errors: sum, wins pp, assignment pp', f['stats'][:, 0].max(), err, err2)
boot = np.vstack([np.ones(25), np.random.default_rng(42).multinomial(25, np.full(25, .04), 5000)]) / 25


def compare(name, x):
    values = boot @ x
    table = np.vstack((values[0], np.quantile(values[1:], [.025, .975], axis=0))).T
    print(name, ' '.join('%.5f [%.5f,%.5f]' % tuple(row) for row in table), (x > 0).sum(0))


print('single % | same photo % | both wrong % | assignment % | centered % | standardized diagonal')
orig = a[0]
print('OO', np.round(orig.mean(0), 6))
for i, mode in enumerate(f['modes'][1:]):
    ox, xx, xo = a[1 + 3*i:4 + 3*i]
    print(mode, '1-cos sk ph', f['shifts'][1+i], 'same index ph sk', f['stats'][2*i:2*i+2, 1])
    for k, t in zip(['OX', 'XX', 'XO'], (ox, xx, xo)):
        print(k, np.round(t.mean(0), 6))
    compare('photo minus sketch', xo - ox)
    compare('both restored', orig - xx)
    print('single win difference = -same/2 -wrong', np.round((xo - ox).mean(0)[1:3] * [-.5, -1], 6))
