import torch

from tf_sbir.query_key_dependence import factor


def test_crossed_factors_are_complete_and_do_not_use_other_test_images():
    torch.manual_seed(42)
    k = torch.randn(7, 3, 11, 4, dtype=torch.double)
    ref = torch.randn_like(k[0])
    cur = torch.randn(7, 3, 4, dtype=k.dtype)
    start, shift = torch.randn_like(cur), torch.randn_like(cur[0])
    p, g, err = factor(k, ref, cur, start, shift)
    assert err.max() < 1e-10 and p.shape == (16, 7, 3, 11)
    torch.testing.assert_close(g.sum((1, 2)), torch.ones(7, dtype=k.dtype))
    torch.testing.assert_close(p[:, :1], factor(k[:1], ref, cur[:1], start[:1], shift)[0])
    torch.testing.assert_close(p, factor(k+1., ref-5., cur, start, shift)[0])
    null, _, _ = factor(k, ref*0., cur, start, shift)
    torch.testing.assert_close(null[10], p[0])
    torch.testing.assert_close(null[5], p[-1])
    torch.testing.assert_close(null[[12, 3]], p[[12, 3]])
