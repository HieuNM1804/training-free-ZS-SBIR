from itertools import permutations

import torch

from tf_sbir.photo_error_coupling import moments, lower_bound


def test_enumerated_permutations_with_ties_and_signed_geometry():
    g = torch.tensor([[0., -1., 2., 3., 3.], [0., -1., 1., -2., -3.],
                      [1., -.25, 1., 0., 2.], [2., -1., 3., 3., -1.]], dtype=torch.double)
    p = torch.tensor([[0., .5, 1., .5, .25]], dtype=torch.double).repeat(len(g), 1)
    t = torch.tensor([1., -.5, 0., -1.], dtype=torch.double)
    counts = torch.stack([((g * p[:, order]) > t[:, None]).sum(1) for order in permutations(range(5))]).double()
    mean, var = moments(g, p, t)
    torch.testing.assert_close(mean, counts.mean(0))
    torch.testing.assert_close(var, counts.var(0, unbiased=False))
    for k in range(1, 6):
        assert (lower_bound(mean, var, k) <= (counts < k).double().mean(0) + 1e-12).all()


def test_zero_variance_and_singleton_distractors():
    m, v = moments(torch.tensor([[1.], [1.]]), torch.tensor([[.5], [1.]]), torch.tensor([.5, .5]))
    torch.testing.assert_close(m, torch.tensor([0., 1.], dtype=torch.double))
    torch.testing.assert_close(v, torch.zeros_like(m))
    torch.testing.assert_close(lower_bound(m, v, 1), 1. - m)
