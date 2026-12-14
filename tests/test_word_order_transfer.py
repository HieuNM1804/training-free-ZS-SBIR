"""Test each intervention against explicit ordering, ties and row-wise invariants."""

import pytest
import torch

from tf_sbir.word_order_transfer import exchange, restore_entropy, entropy


def test_rank_and_mass_cross_without_changing_the_marginal_multiset():
    x = torch.tensor([[[0., 1., 2., 3.], [3., 1., 1., 0.], [1., 1., 1., 1.]],
                      [[2., 7., 3., 0.], [1., 2., 0., 1.], [2., 5., 0., 1.]]])
    p = x.log_softmax(-1).exp()
    views = exchange(x)
    assert len(views) == 8
    for (a, b, c), view in views.items():
        for i in range(x.shape[1]):
            forced = int(x[a, i].argmax())
            remaining = [j for j in range(x.size(-1)) if j != forced]
            expected = [forced]+sorted(remaining, key=lambda j: -float(x[b, i, j]))
            torch.testing.assert_close(view[i, expected], p[c, i].sort(descending=True).values,
                                       atol=0, rtol=0)
        if a == b == c:
            assert torch.equal(view, p[c])
        torch.testing.assert_close(view[:1], exchange(x[:, :1])[a, b, c])
    assert torch.equal(views[1, 0, 1][0], views[1, 1, 1][0]) is False


def test_entropy_control_restores_only_sharpened_images():
    a = torch.tensor([[3., -1., 2.], [0., 1., 2.], [1., 3., 4.], [0., 0., 0.]])
    b = torch.stack([a[0]*.5, -5.*a[1], a[2], a[1]])
    p, scale, error = restore_entropy(a, b)
    assert scale[0] == 1 and scale[2] == 1
    assert 0 < scale[1] < 1 and scale[3] < 1e-6
    assert error.max() < 1e-9
    torch.testing.assert_close(p.argmax(-1)[:3], b.argmax(-1)[:3])
    torch.testing.assert_close(-(p*p.log()).sum(-1, keepdim=True),
                               torch.maximum(entropy(a), entropy(b)))
    torch.testing.assert_close(p[2], b[2].log_softmax(-1).exp(), rtol=0, atol=0)


def test_malformed_logits_fail():
    with pytest.raises(ValueError):
        exchange(torch.zeros(1, 7, 3))
    with pytest.raises(ValueError):
        exchange(torch.full((2, 4, 3), torch.nan))
