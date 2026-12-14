import torch
from torch.nn import functional as F

from tf_sbir.value_origin_invariance import probe, read, views


def test_functionally_equal_qkv_can_move_normalized_readout():
    torch.manual_seed(42)
    inputs = ((11, 6, 12), (12,), (3, 12), (36, 12), (36,), (12, 12), (12,), (12, 9))
    z, beta, bank, qkv, bias, output, gain, proj = [torch.randn(s, dtype=torch.double) for s in inputs]
    e, offset = probe(z, beta, bank, qkv, bias, output, gain, proj)
    assert e.max() < 1e-10
    p = F.linear(z, bank).transpose(1, 2).softmax(-1)
    y = read(z, p, qkv.chunk(3)[2], output, gain, proj)
    x = views(y, offset)
    assert (x["folded"]-x["original"]).abs().max() > 1e-3
    torch.testing.assert_close(x["quotient_mirror"]-x["quotient"], offset.expand_as(y))
    for k, u in x.items():
        torch.testing.assert_close(views(y[:1], offset)[k], u[:1])


def test_anchor_geometry_before_unit_norm_is_translation_invariant():
    torch.manual_seed(42)
    y = torch.randn((29, 9), dtype=torch.double)
    def whiten(v):
        a = v[:15]-v[:15].mean(0)
        d, u = torch.linalg.eigh(a.T @ a)
        w = (u/(d+d.mean()).sqrt()) @ u.T
        return F.normalize((v[15:]-v[:15].mean(0)) @ w)
    table = {k: whiten(x) for k, x in views(y, torch.randn_like(y[0])).items()}
    torch.testing.assert_close(table["quotient"], table["quotient_mirror"])
    torch.testing.assert_close(table["quotient"], table["quotient_folded"])
    assert (table["folded"]-table["original"]).abs().max() > 1e-3


def test_three_factors_close_for_each_origin_and_each_row(monkeypatch):
    from tf_sbir import value_origin_factors as factors

    def geometry(v):
        mu = v.mean(0, keepdim=True)
        d, u = torch.linalg.eigh((v-mu).T @ (v-mu)/len(v))
        return mu, (u/(d+d.mean()).sqrt()) @ u.T, None
    monkeypatch.setattr(factors, "geometry", geometry)
    torch.manual_seed(42)
    x = torch.randn(33, 9, dtype=torch.double)
    shift = torch.randn(9, dtype=torch.double)
    params = factors.split_reference(x[:20], shift)
    y, z, e = factors.factor(x[20:], params)
    assert e.max() < 1e-11 and len(y) == 22 and z.shape == (13, 3, 4)
    single = factors.factor(x[20:21], params)[0]
    for name, v in y.items():
        torch.testing.assert_close(single[name], v[:1])
    for name in ("native", "folded", "mirror"):
        torch.testing.assert_close(z[:, 0, 3], z[:, 1, 3])
        torch.testing.assert_close(y[name+"111"].norm(dim=1), torch.ones_like(x[20:, 0]))


def test_full_affine_read_is_unchanged_for_either_origin():
    from tf_sbir.value_origin_message import verify

    torch.manual_seed(42)
    shapes = ((3, 9, 12), (3, 3, 9), (12,), (12, 12), (12,), (12, 12), (12,), (12,), (12, 7))
    z, a, *remaining = [torch.randn(shape, dtype=torch.double) for shape in shapes]
    weights = a.softmax(-1)
    assert verify(z, weights, *remaining).max() < 1e-10
    assert verify(z, weights*.5, *remaining).min() > .01
