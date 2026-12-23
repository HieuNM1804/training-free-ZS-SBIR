"""Matched endpoints across two decompositions of the last CLS MLP write. Post hoc."""
from pathlib import Path
import numpy as np

d = Path(__file__).resolve().parents[2] / 'docs/results/ext1-pair-replay'
f, g, h = [np.load(d / ('role_' + s + '.npz')) for s in ('parity', 'writecycle', 'reciprocalread')]
for key in ('ck', 'rm', 'ref'):
    assert f[key] == g[key] == h[key]
# First donor cycle (seed 42). Only AP and source wins have the same definitions.
a = f['a'][1][:, :, [0, 2]]
b = g['a'][:3, 0][:, :, [0, 2]]
c = h['a'][:4, 0][:, :, [0, 2]]
n = h['a'][0, 1][:, [0, 2]]
np.testing.assert_allclose(n, np.stack([np.load(d / 'role_survival.npz')['n'], np.full(25, 100)], 1), atol=1e-10, rtol=0)
np.testing.assert_array_equal(g['a'][:3, 1][:, :, [0, 2]], np.repeat(n[None], 3, axis=0))
w = np.vstack([np.ones(25), np.random.default_rng(42).multinomial(25, np.full(25, .04), 5000)])
print('Ext1 z, AP and source-vs-99, seed 42, 25 paired class clusters')
for tag, diff in [('native', a[3]-c[0]), ('removed', a[0]-c[3]), ('donor', a[4]-b[2])]:
    err = np.max(np.abs(diff/n), axis=0)
    print(tag, 'max class error (fraction)', err, 'global difference (pp)', 100*diff.sum(0)/n.sum(0))
    assert np.all(err < [1e-6, 7e-4])
for tag, ix, other in [('exchange', 4, b[2]+c[0]-b[0]-b[1]), ('zero', 0, c[0]+c[3]-c[1]-c[2])]:
    parity = a[3]+a[ix]-a[ix+1]-a[ix+2]
    for key, x in [('odd-even', parity), ('patch-mean-remainder', other), ('difference', parity-other)]:
        v = 100*(w@x)/(w@n)
        parts = np.vstack([v[0], np.quantile(v[1:], [.025, .975], axis=0)]).T
        print(tag, key, ' '.join('%.4f [%.4f,%.4f]' % tuple(t) for t in parts), (x > 0).sum(0))
