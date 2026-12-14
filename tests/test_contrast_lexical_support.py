"""Tests use synthetic patch profiles only."""

import torch

from tf_sbir.contrast_lexical_support import coordinate, support


def test_nonnegative_affine_profile_is_exact_and_beats_a_grid():
    torch.manual_seed(42)
    field = torch.randn(5, 9, dtype=torch.double)
    a = torch.randn(5, 9, dtype=torch.double).softmax(-1)
    p = (6*torch.randn(5, 9, 7, dtype=torch.double)).softmax(-1)
    m, optimum, signed, upper, t = support(a, p, field)
    z = coordinate(a, field)
    aux = (1+z[:, :, None]*t[:, None, :])/(1+t[:, None, :].square()).sqrt()
    assert aux.min() > -1e-12
    torch.testing.assert_close((a[:, :, None]*aux.square()).sum(1), torch.ones_like(m))
    torch.testing.assert_close((a[:, :, None]*aux*p.sqrt()).sum(1), optimum)
    assert (m <= optimum+1e-12).all() and (optimum <= signed+1e-12).all()
    assert (signed <= upper+1e-12).all() and (signed-optimum).max() > 1e-4
    torch.testing.assert_close(support(a, p, 9-3*field)[1], optimum)
    low = -1/z.max(1).values
    high = -1/z.min(1).values
    s = torch.linspace(0., 1., 2001, dtype=torch.double)[None, :]
    grid = low[:, None]*(1-s)+high[:, None]*s
    v = (1+z[:, None]*grid[:, :, None])/(1+grid[:, :, None].square()).sqrt()
    trial = (v @ (a[:, :, None]*p.sqrt())).max(1).values
    assert (trial <= optimum+1e-12).all()
    torch.testing.assert_close(optimum, trial, atol=2e-6, rtol=0)


def test_constant_field_zero_mass_and_exact_two_position_fit():
    torch.manual_seed(42)
    a = torch.tensor([[.4, .6, 0.]], dtype=torch.double)
    p = torch.rand(1, 3, 6, dtype=torch.double).softmax(-1)
    p[:, :, 2] = 0
    field = torch.tensor([[0., 1., -200.]], dtype=torch.double)
    base, c, signed, upper, t = support(a, p, field)
    torch.testing.assert_close(c, upper)
    torch.testing.assert_close(signed, upper)
    assert (upper >= base-1e-12).all() and torch.isfinite(t).all()
    torch.testing.assert_close(support(a, p, torch.ones_like(a))[1], base)
