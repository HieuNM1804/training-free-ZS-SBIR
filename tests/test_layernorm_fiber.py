"""Check the two readout constraints independently of the experiment runner."""

import torch
from torch.nn import functional as F

from tf_sbir.layernorm_fiber import hidden_basis, orbit


def test_equal_readout_including_affine_gain_and_frozen_mlp():
    rng = torch.Generator().manual_seed(42)

    def sample(*shape):
        return torch.randn(*shape, dtype=torch.float64, generator=rng)

    projection, gain, bias = sample(40, 16), sample(40), sample(40)
    h, reference, fixed = (sample(12, 40) for _ in range(3))
    basis = hidden_basis(projection, gain)
    assert basis.shape == (40, 23)

    def endpoint(state):
        return F.layer_norm(state, (40,), gain, bias) @ projection

    edits = orbit(h, reference, fixed, basis)
    singleton = orbit(h[:1], reference[:1], fixed[:1], basis)
    distances = []
    for k, d in edits.items():
        torch.testing.assert_close(singleton[k], d[:1], atol=1e-12, rtol=0)
        torch.testing.assert_close((h + d).mean(1), h.mean(1), atol=1e-12, rtol=0)
        for point in (h, h + fixed):
            torch.testing.assert_close(endpoint(point + d), endpoint(point), atol=1e-11, rtol=0)
        distances.append(d.norm(dim=1))
    assert min(distances[0]) > .1
    for other in distances[1:]:
        torch.testing.assert_close(other, distances[0], atol=1e-11, rtol=0)
    nearest = (h + edits["toward"] - reference).norm(dim=1)
    for k in ("away", "matched"):
        assert (nearest < (h + edits[k] - reference).norm(dim=1)).all()
    # The MLP is allowed to change its output after this intervention.
    matrix = sample(40, 40)
    original = F.gelu(h @ matrix)
    d = orbit(h, reference, original, basis)["toward"]
    assert (endpoint(h + d + F.gelu((h + d) @ matrix)) - endpoint(h + original)).abs().max() > .1


def test_zero_radius_and_target_leave_the_state_fixed():
    basis = torch.eye(10, dtype=torch.float64)[:, :5]
    nonzero = torch.arange(10, dtype=torch.float64).expand(3, 10)
    zero = torch.zeros_like(nonzero)
    for h, target in ((zero, nonzero), (nonzero, zero), (nonzero, nonzero)):
        for delta in orbit(h, target, zero, basis).values():
            torch.testing.assert_close(delta, zero, atol=1e-12, rtol=0)
