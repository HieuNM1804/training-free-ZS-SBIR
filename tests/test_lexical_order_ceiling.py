from itertools import permutations

import torch

from tf_sbir.lexical_order_ceiling import factors, parts


def test_sorted_bound_matches_exact_search_on_positive_vectors():
    q = torch.tensor([[.1, .2, .3, .4], [.25, .25, .25, .25]], dtype=torch.double)
    p = torch.tensor([[.35, .5, .05, .1], [.01, .09, .1, .8], [.1, .1, .1, .7]], dtype=torch.double)
    raw, capacity, upper = parts(q, p)
    exhaustive = torch.stack([q @ p[:, perm].T for perm in permutations(range(4))]).amax(0)
    torch.testing.assert_close(capacity, exhaustive)
    assert ((raw <= capacity+1e-12) & (capacity <= upper+1e-12)).all()
    assert capacity[0, 1] < upper[0, 1]
    torch.testing.assert_close(raw[1], capacity[1])
    torch.testing.assert_close(raw[:, 1], capacity[:, 1])
    torch.testing.assert_close(parts(q, p.flip(1))[1], capacity)


def test_two_factorizations_keep_sign_and_do_not_mix_gallery_rows():
    rng = torch.Generator().manual_seed(42)
    q, y = [torch.rand(n, 11, generator=rng).softmax(-1) for n in (5, 9)]
    g = torch.randn(5, 9, generator=rng)
    g[0, 0] = 0
    scores, err = factors(g, q, y)
    assert err.max() < 1e-6
    alone, _ = factors(g[1:2, 6:7], q[1:2], y[6:7])
    for key, value in scores.items():
        assert (g.sign() == value.sign()).all()
        torch.testing.assert_close(alone[key], value[1:2, 6:7])
    torch.testing.assert_close(scores["recos"]*scores["capacity"], g*scores["original"])
    torch.testing.assert_close(scores["cosine"]*scores["norm"], g*scores["original"])
