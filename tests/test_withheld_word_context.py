import torch

from tf_sbir.withheld_word_context import statistics, diagnostics, corroboration, direct


def test_held_word_is_excluded_and_linear_reduction_matches_explicit_draws():
    torch.manual_seed(42)
    y = torch.randn(31, 7, dtype=torch.double).softmax(1)
    p = torch.randn(14, 7, dtype=torch.double).softmax(1)
    i = torch.arange(len(p))
    w = i % 7
    model = statistics(y)
    out = corroboration(p, model)
    torch.testing.assert_close(out[i, w], direct(p, y, w))
    p[i, w] *= 500
    p = p/p.sum(1, keepdim=True)
    torch.testing.assert_close(corroboration(p, model)[i, w], out[i, w])
    torch.testing.assert_close(corroboration(p[:1], model), corroboration(p, model)[:1])
    torch.testing.assert_close(corroboration(p, statistics(y.repeat(2, 1))), corroboration(p, model))


def test_equal_word_prior_and_rare_near_point_reference():
    torch.manual_seed(42)
    y = torch.randn(22, 7, dtype=torch.double).softmax(1)
    y[0, 1] = 1e12
    p = torch.ones(7, 7, dtype=torch.double)/7
    factors = diagnostics(p, statistics(y), statistics(y[::2]), statistics(y[1::2]))
    # A uniform context is equally likely to match each reference after excluding w.
    torch.testing.assert_close(factors[:, :5, :5], torch.zeros_like(factors[:, :5, :5]))
    same = y[1].expand(9, -1)
    torch.testing.assert_close(corroboration(y[1:], statistics(same)), torch.ones_like(y[1:]))
