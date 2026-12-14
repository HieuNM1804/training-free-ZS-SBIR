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
