import torch
import pytest

from tf_sbir import prefix_mass_transport as m


def brute(a, b, h):
    left, right = a.cumsum(1)[:, :, None], b.cumsum(1)[:, None, :]
    joint = (torch.minimum(left, right)-torch.maximum(left-a[:, :, None], right-b[:, None, :])).clamp_min(0)
    torch.testing.assert_close(joint.sum(1), b)
    torch.testing.assert_close(joint.sum(2), a)
    w = h*(a>0)
    w = w/w.sum(1, keepdim=True)
    return (joint*(w/torch.where(a>0, a, 1.))[:, :, None]).sum(1)


def test_exact_decomposition():
    p = torch.tensor([[.4, .4, .1, .1], [.5, .25, .25, .0]], dtype=torch.double)
    weights = torch.tensor([[0., .6, .0, .4], [.25, .0, .75, .0]], dtype=torch.double)
    torch.testing.assert_close(m.encode(p), weights)
    torch.testing.assert_close(m.decode(weights), p)
    query = torch.tensor([.11, .12, .22, .55], dtype=p.dtype)
    torch.testing.assert_close(weights@(query.cumsum(0)/m.indices(query)), p@query)


def test_transport_matches_full_coupling_and_controls():
    rng = torch.Generator().manual_seed(7)
    a, b, h = [m.encode(m.descending(torch.rand(21, 18, generator=rng))) for _ in range(3)]
    a[1, :4] = 0
    b[2, -5:] = 0
    a /= a.sum(1, keepdim=True)
    b /= b.sum(1, keepdim=True)
    torch.testing.assert_close(m.carry(a, b, h), brute(a, b, h))
    torch.testing.assert_close(m.carry(a, b, h, True), brute(a, b.flip(1), h).flip(1))
    torch.testing.assert_close(m.carry(a, b, a), b)
    torch.testing.assert_close(m.carry(a, b, a, True), b)
    torch.testing.assert_close(m.carry(a, a, h), brute(a, a, h))
    with pytest.raises(ValueError):
        m.carry(a, b[1:], h)


def test_same_photo_alone_or_batched():
    rng = torch.Generator().manual_seed(17)
    x, c, y, z = [torch.randn(n, 33, generator=rng).softmax(1) for n in (8, 8, 19, 19)]
    alone, group = m.conditions(x[:1], c[:1], y, z), m.conditions(x, c, y, z)
    for k in group:
        torch.testing.assert_close(alone[k], group[k][:1])
        p = group[k].gather(1, x.argsort(dim=1, descending=True))
        assert (p[:, :-1]>=p[:, 1:]).all()
        torch.testing.assert_close(p.sum(1), torch.ones(len(x)))
    assert not torch.allclose(group["prefix"], group["rank"])


def test_point_mass_and_absent_prior():
    x = torch.eye(4, dtype=torch.double)
    z = torch.full_like(x, .25)
    torch.testing.assert_close(m.carry(x, z, x[0]), z)
    torch.testing.assert_close(m.carry(z, x, z[0]), x)
