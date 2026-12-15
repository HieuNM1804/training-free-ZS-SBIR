import pytest
import torch
from torch.nn import functional as F

from tf_sbir import photo_preference_depth as model


def test_weighted_ties_preserve_duplicates():
    scores = torch.tensor([[1., 3., 1., 1., 0.], [0., 0., 0., 0., 0.]])
    expected = torch.tensor([[1/3, 1., 1/3, 1/3, 0.], [.4]*5], dtype=torch.double)
    torch.testing.assert_close(model.weights(scores, 2), expected)
    with pytest.raises(ValueError):
        model.weights(scores, 5)


def test_foreign_source_donors_and_overlap():
    # Unequal redraw multiplicities make averaging per source distinguishable.
    src = torch.tensor([0, 0, 1, 1, 1, 3, 4])
    rng = torch.Generator().manual_seed(42)
    k, n = 3, 8
    p, q = [model.weights(torch.randint(4, (len(src), n), generator=rng), k) for _ in range(2)]
    d = model.donors(q, src)
    rows = torch.stack([q[src!=i].sum(0) for i in src])
    torch.testing.assert_close(d, rows)
    count = len(src)-torch.bincount(src)[src]
    raw = torch.stack([a@b/k for a, i in zip(p, src) for b, j in zip(q, src) if i!=j])
    assert len(raw)==count.sum()
    actual = model.overlap(p, d, count, k)
    torch.testing.assert_close(actual, (raw.mean()-k/n)/(1-k/n))
    torch.testing.assert_close(actual, model.overlap(q, model.donors(p, src), count, k))
    assert abs(model.overlap(torch.full_like(q, k/n), d, count, k))<1e-12


def test_two_sides_and_invariance():
    rng = torch.Generator().manual_seed(56)
    def features(n):
        return F.normalize(torch.randn((n, 3, 8), generator=rng, dtype=torch.double), dim=-1)
    q, g = features(6), features(15)
    q[:, 0] = g[:, 0] = q[0, 0].clone()
    words = features(11)[:, -1]
    profiles = model.levels(g, words)
    native = q[:, -1]@g[:, -1].T
    tables = [native, native.square(), native, -native]
    src, k = torch.tensor([1, 1, 4, 3, 4, 1]), 3
    actual = model.audit(tables, q, g, profiles, src, k)
    hist, fixed, exposure, total = actual
    assert total==6**2-3**2-2**2-1 and hist.shape==(3, 3, len(model.METRICS))
    assert hist[0, :2, :5].abs().max()<1e-12
    assert abs(hist[0, 2, 0]-1)<1e-12
    torch.testing.assert_close(hist[-1], fixed[:1].expand(3, -1))
    torch.testing.assert_close(exposure[:, -1, 0], fixed[:, 7])
    torch.testing.assert_close(fixed[:, 1:5], fixed[:, 1:5].T)
    assert abs(fixed[-1, -1]-1)<1e-12
    r = torch.randperm(len(g), generator=rng)
    j = torch.randperm(len(q), generator=rng)
    moved = model.audit([s[j][:, r] for s in tables], q[j], g[r], profiles[r], r.argsort()[src[j]], k)
    torch.testing.assert_close(moved, actual)


def test_constant_source_preference():
    q, g = torch.ones(5, 2, 3), torch.ones(8, 2, 3)
    src = torch.arange(5)
    history, fixed, exposure, _ = model.audit([torch.ones(5, 8)]*4, q, g,
                                              torch.randn(8, 2, 3, dtype=torch.double), src, 2)
    assert history[..., :5].abs().max()<1e-12 and exposure.abs().max()<1e-12
    assert (fixed[:, 5]==.25).all() and (fixed[:, 6]==.5).all()
    assert (fixed[:, 8]==fixed[:, 5]).all()
