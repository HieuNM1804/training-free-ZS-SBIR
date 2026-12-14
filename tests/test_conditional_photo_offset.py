import pytest
import torch
from torch.nn import functional as F

from tf_sbir.conditional_photo_offset import adjust, centroids, offsets


def test_offset_preserves_the_mean_and_removes_first_order_candidate_preference():
    gen = torch.Generator().manual_seed(42)
    p = torch.randn(11, 7, generator=gen, dtype=torch.float64).softmax(-1)
    v = F.normalize(torch.randn(11, 4, generator=gen, dtype=torch.float64))
    p[9], v[9] = p[0].clone(), v[0].clone()
    mu, n = centroids(p, v)
    assert ((n > 1) & (n <= 11)).all()
    df = offsets(p, v, mu)
    torch.testing.assert_close(df.sum(0), torch.zeros(7, dtype=v.dtype), atol=1e-12, rtol=0)
    # Fix one word. The expected corrected score is constant over photos for a
    # reference-distributed query, and unchanged over photos for any fixed query.
    for w in range(p.size(1)):
        a = p[:, w]/p[:, w].sum()
        old = v @ v.T
        new = old-df[:, w]/p[:, w]
        torch.testing.assert_close(a @ new, mu[w].square().sum().expand(len(v)))
        torch.testing.assert_close(new @ a, old @ a)
        torch.testing.assert_close(new[0]-new[1], old[0]-old[1])
    torch.testing.assert_close(df[9], df[0])


def test_factorized_and_direct_word_sum_match_for_independent_queries():
    gen = torch.Generator().manual_seed(24)
    x, y = [torch.randn(n, 9, generator=gen).softmax(-1) for n in (5, 8)]
    a, b = [F.normalize(torch.randn(n, 7, generator=gen)) for n in (5, 8)]
    mu = torch.randn(9, 7, generator=gen)
    t, likelihood = torch.randn(5, 8, generator=gen), torch.rand(5, 8, generator=gen)
    v = a @ b.T
    base = (x @ y.T)*((t+v)/2)*likelihood
    offset = offsets(y, b, mu)
    actual = adjust(base, x, offset, likelihood)
    expected = torch.zeros_like(actual)
    for w in range(9):
        dw = (b-mu[w]) @ mu[w]
        expected += x[:, w, None]*y[:, w]*(v-dw+t)*likelihood/2
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(actual[2:3, 4:], adjust(base[2:3, 4:], x[2:3], offset[4:], likelihood[2:3, 4:]))


def test_missing_support_rejected():
    with pytest.raises(ValueError):
        centroids(torch.tensor([[0., 1.]]), torch.ones(1, 3))


def test_reference_pairs_match_exhaustive_sum_including_equal_content():
    from tf_sbir.paired_photo_offset import parameters, offset

    x = torch.tensor([[2., 5.], [0., 3.], [2., 5.], [4., 7.]], dtype=torch.float64)
    p = torch.tensor([[.3, .7], [.1, .9], [.3, .7], [.8, .2]], dtype=torch.float64)
    y, q = x.roll(1, 0), p.roll(1, 0)
    expected, weight = torch.zeros_like(q), torch.zeros_like(q[0])
    for i in range(len(x)):
        for j in range(len(x)):
            if i != j:
                weight += p[i]*p[j]
                expected += p[i]*p[j]*q*((y-x[j]) @ x[i])[:, None]
    torch.testing.assert_close(offset(q, y, parameters(p, x)), expected/weight)
    with pytest.raises(ValueError):
        parameters(p[:1], x[:1])
