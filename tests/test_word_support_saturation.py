import torch
from tf_sbir.word_support_saturation import response, one_vs_rest, audit


def test_monotone_observed_support_and_invariant_odds():
    gen = torch.Generator().manual_seed(42)
    x = torch.randn(6, 49, 13, generator=gen, dtype=torch.double)
    mass = torch.rand(6, 49, generator=gen, dtype=torch.double)
    mass /= mass.sum(1, keepdim=True)
    base, z = response(x, mass)
    trial = x.clone()
    trial[:, :, 3] += 5.
    changed, _ = response(trial, mass)
    assert torch.all(changed["observed"][:, 3] > base["observed"][:, 3])
    torch.testing.assert_close(changed["exclusive"][:, 3], base["exclusive"][:, 3])
    assert torch.all(base["observed"] >= base["exclusive"] - 1e-12)
    assert base["derivative"].min() >= 0.
    checks = audit(mass, x, base, z)
    assert checks["minimum_derivative"] >= -1e-12
    for key in ("prior", "invariant", "derivative", "order"):
        assert abs(checks[key]) < 1e-9


def test_numerically_stable_exclusion_and_row_shifts():
    x = torch.tensor([[[500., 4., 2.], [3., -500., -400.]]], dtype=torch.double)
    expected = torch.stack([x[:, :, j] - x[:, :, [k for k in range(3) if k != j]].logsumexp(-1)
                            for j in range(3)], dim=-1)
    actual = one_vs_rest(x)
    torch.testing.assert_close(expected, actual)
    torch.testing.assert_close(one_vs_rest(x + torch.tensor([[[49.], [-987.]]])), actual)
    assert actual.isfinite().all()


def test_constant_word_profile_has_no_evidence_penalty():
    x = torch.tensor([[[0., 1., 2.], [10., 11., 12.]]], dtype=torch.double)
    mass = torch.tensor([[.75, .25]], dtype=torch.double)
    coeff, _ = response(x, mass)
    for tag in ("observed", "exclusive", "derivative"):
        torch.testing.assert_close(coeff[tag], torch.zeros_like(coeff[tag]))
