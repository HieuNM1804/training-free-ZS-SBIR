import torch
from torch.nn import functional as F

from tf_sbir import word_switch_plane as m


def test_reflection_preserves_every_endpoint_and_gram_entry():
    rng = torch.Generator().manual_seed(42)
    u0, u1 = F.normalize(torch.randn(2, 3, 12, generator=rng, dtype=torch.double), dim=-1)
    d = torch.randn(3, 4, 12, generator=rng, dtype=torch.double)
    du = torch.cat((d, (u1-u0-d.sum(1))[:, None, :]), 1)
    w = F.normalize(torch.randn(8, 12, generator=rng, dtype=torch.double))
    z, stats, ids, err = m.contrast(u0, u1, du, w)
    assert err.max()<1e-10 and stats.shape==(3, 6)
    axes = m.basis(u0, u1)
    other = m.turn(du, axes)
    torch.testing.assert_close(m.turn(other, axes), du)
    torch.testing.assert_close(u0+other.sum(1), u1)
    flipped, measures, choices, _ = m.contrast(u0, u1, other, w)
    # The off-plane norm is fixed, but its ratio to the resulting map need not be.
    fixed = [0, 1, 2, 4, 5]
    torch.testing.assert_close(measures[:, fixed], stats[:, fixed])
    torch.testing.assert_close(measures[:, 3], z[:, 4].norm(dim=1)/z[:, 5].norm(dim=1))
    torch.testing.assert_close(choices, ids)
    torch.testing.assert_close(z[:, 0], flipped[:, 5])
    torch.testing.assert_close(z[:, 4], -flipped[:, 4])
    torch.testing.assert_close(z[:, 1]+z[:, 2], (z[:, 0]+flipped[:, 0])/2)
    torch.testing.assert_close(m.unit(z[:, 1]), stats[:, 1:2].sub(stats[:, :1]).sign()*m.unit(z[:, 6]))


def test_contributions_entirely_in_the_plane():
    u0, u1 = torch.eye(4, dtype=torch.double)[:2, None, :]
    du = torch.stack((-u0, u1), dim=1)
    z, _, _, _ = m.contrast(u0, u1, du, torch.eye(4, dtype=torch.double))
    assert z[:, 4].abs().max()<1e-10
    torch.testing.assert_close(z[:, 0], z[:, 5])
