import torch
from torch.nn import functional as F

from tf_sbir.contrast_query_constraint import correct, routes


def fixture():
    torch.manual_seed(42)
    keys = torch.randn(5, 3, 11, 4, dtype=torch.double)
    w = torch.randn(3, 4, 12, dtype=torch.double)
    b = torch.randn(3, 4, dtype=torch.double)
    shift = torch.randn(5, 12, dtype=torch.double)
    current = torch.randn_like(shift)
    u = torch.randn(5, 11, dtype=torch.double)
    u = F.normalize(u-u.mean(1, keepdim=True), dim=1)
    return keys, w, b, shift+current, current, u, torch.randperm(11)


def test_minimality_and_constant_key_bias():
    keys, w, _, start, end, u, _ = fixture()
    delta = start-end
    for basis in (u, u*0.):
        move, a = correct(keys, w, delta, basis)
        alternative = torch.randn_like(delta)
        null = alternative-correct(keys, w, alternative, basis)[0]
        torch.testing.assert_close(a @ move[:, :, None], a @ delta[:, :, None])
        torch.testing.assert_close((null+move).square().sum(-1), null.square().sum(-1)+move.square().sum(-1))
        biased = keys+torch.randn(1, 3, 1, 4)
        torch.testing.assert_close(correct(biased, w, delta, basis)[0], move)
    assert move.abs().max() == 0


def test_log_probability_identity_and_batch_invariance():
    keys, w, b, start, end, u, order = fixture()
    keys[:, 1] = keys[:, 2]
    w[1] = w[2]
    weights, meta, err = routes(keys, w, b, start, end, u, order)
    assert err.max() < 1e-9
    assert (meta[:, -1] == 2).all()
    torch.testing.assert_close(meta[:, 0], meta[:, 4])
    torch.testing.assert_close(meta[:, 0].square()+meta[:, 1].square(), meta[:, 2].square())
    torch.testing.assert_close(weights.sum(-1), torch.ones_like(weights[..., 0]))
    solo = routes(keys[:1], w, b, start[:1], end[:1], u[:1], order)[0]
    torch.testing.assert_close(weights[:, :1], solo)
    s = (weights.double().log()*u[None, :, None]).sum(-1)
    for i, j in ((0, 2), (0, 6), (1, 3), (1, 5)):
        torch.testing.assert_close(s[i], s[j], rtol=1e-6, atol=1e-6)


def test_zero_contrast_is_a_no_op():
    keys, w, b, start, end, u, order = fixture()
    rows, meta, err = routes(keys, w, b, start, end, u*0., order)
    assert err.max() < 1e-9 and meta[:, 0].max() == 0
    for idx in (2, 4, 5, 6):
        torch.testing.assert_close(rows[idx], rows[1])
