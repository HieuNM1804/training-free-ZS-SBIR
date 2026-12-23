"""Paired effects of sharing a purely conventional head index across domains."""
from pathlib import Path
from hashlib import sha256
import numpy as np

p = Path(__file__).resolve()
d = p.parents[2]/'docs/results/ext1-pair-replay'


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


ref = np.load(d/'role_posnull.npz')
base = np.column_stack((ref['a'][0, 0], ref['extra'][0]))
n = np.column_stack((ref['a'][0, 1], ref['a'][0, 1, :, :2]))
W = np.vstack([np.ones(25), np.random.default_rng(42).multinomial(25, np.full(25, .04), 5000)])
print('mAP P100 source mAP200 P200')
print('OO', np.round(100*base.sum(0)/n.sum(0), 6))
files = {}
for i, stem in enumerate(('role_addressclass', 'role_crossindex')):
    for j, s in enumerate(('', '43')):
        name = stem+s
        path = d/(name+'.npz')
        f = np.load(path)
        seeds = (42+j, 42+(i ^ j))
        if i == 0:
            assert f['seed'] == seeds[0] == seeds[1]
        else:
            assert f['seeds'].tolist() == list(seeds)
            np.testing.assert_array_equal(f['stats'][0], files[(seeds[1],)*2]['stats'][0])
            np.testing.assert_array_equal(f['stats'][1], files[(seeds[0],)*2]['stats'][1])
        for k in ('ck', 'sk', 'ph', 'ev'):
            assert f[k] == ref[k]
        for k, key in [('code', name), ('body', stem), ('pair', 'role_addresspair'),
                       ('re', 'role_reindex'), ('rad', 'radial')]:
            assert f[k] == sha(p.with_name(key+'.py'))
        np.testing.assert_array_equal(f['n'], n[:, 0])
        assert f['err'] < 1e-6 and f['stats'][:, 0].max() < 1e-10
        a = f['sums']
        assert a.shape == (25, 5) and (a >= 0).all() and (a <= n+1e-6).all()
        print(seeds, f['gpu'], sha(path), 'err', float(f['err']), np.round(100*a.sum(0)/n.sum(0), 6))
        files[seeds] = f


def effect(name, a):
    delta = 100*(W@a)/(W@n)
    ci = np.vstack([delta[0], np.quantile(delta[1:], [.025, .975], axis=0)]).T
    print(name, ' '.join('%.5f [%.5f,%.5f]' % tuple(x) for x in ci), (a > 0).sum(0))


aa, bb, ab, ba = [files[u]['sums'] for u in [(42,42), (43,43), (42,43), (43,42)]]
effect('same - different', (aa+bb-ab-ba)/2)
effect('different - OO', (ab+ba)/2-base)
effect('same - OO', (aa+bb)/2-base)
effect('AB - OO', ab-base)
effect('BA - OO', ba-base)
effect('AA - AB', aa-ab)
effect('BB - BA', bb-ba)
