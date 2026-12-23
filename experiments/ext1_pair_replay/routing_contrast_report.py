"""Post-hoc paired class contrast for the same-angle control, Ext-1 only."""
from pathlib import Path
import numpy as np

d = Path(__file__).resolve().parents[2] / 'docs/results/ext1-pair-replay'
x = np.load(d / 'routing_mirror.npz')['x'].astype(np.float64)
y = np.load(d / 'word_collision.npz')['y']
assert x.shape == (14179, 5, 10) and np.isfinite(x).all()
np.testing.assert_array_equal(x[:, 0, 6:8], np.load(d / 'pair_barrier.npz')['x'][:, 12:14])
n = np.bincount(y)
assert len(n) == 25 and n.min() > 0
w = np.random.default_rng(42).multinomial(25, np.full(25, .04), 5000)

def show(label, v):
    t = np.bincount(y, v)
    lo, hi = np.quantile((w @ t) / (w @ n), [.025, .975])
    print(f'{label} {v.mean():.7f} [{lo:.7f}, {hi:.7f}] positive classes {sum(t > 0)}/25')

s = (x[:, 1] - x[:, 2]) / 2
p = (x[:, 3] - x[:, 4]) / 2
for name, z in [('sketch', s), ('photo', p), ('photo minus sketch', p - s)]:
    print(name)
    show('directional AP points', 100 * z[:, 4])
    show('source cosine', z[:, 8])
    show('highest F wrong cosine', z[:, 9])
    show('source minus wrong cosine', z[:, 8] - z[:, 9])
