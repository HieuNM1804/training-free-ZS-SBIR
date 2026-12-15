import torch
from torch.nn import functional as F

from tf_sbir import sketched_word_switch as m


def test_switch_and_retained_competitor():
    words = torch.eye(3, dtype=torch.double)
    a = torch.tensor([[.5, .7, 0.], [.6, .1, .3]], dtype=torch.double)
    b = torch.tensor([[.8, .1, .1], [.8, .15, .05]], dtype=torch.double)
    du = (b-a)[:, None, :]*torch.tensor([.25, .75], dtype=torch.double)[None, :, None]
    drops = b[:, None, :]-du
    detail = torch.ones(2, 2, dtype=torch.double)
    out, fields, choices, err = m.compare(a, b, du, drops, words, detail, detail)
    assert choices.tolist()==[[0, 1], [0, 2]]
    assert fields[:, 7].tolist()==[1., 0.] and err.max()<1e-11
    # If only magnitude varies, the directional explanation must vanish.
    assert out[:, [4, 5, 6, 9]].abs().max()<1e-11
    torch.testing.assert_close(out[:, 2], out[:, 7])


def test_zero_sum_and_location_equivariance():
    rng = torch.Generator().manual_seed(42)
    b = torch.randn((4, 6), generator=rng, dtype=torch.double)
    delta = torch.randn((4, 17, 6), generator=rng, dtype=torch.double)
    a = b-delta.sum(1)
    words = F.normalize(torch.randn((9, 6), generator=rng, dtype=torch.double))
    drops = b[:, None, :]-delta
    texture = torch.randn((4, 17), generator=rng, dtype=torch.double)
    r = torch.randperm(17, generator=rng)
    out, stats, ids, err = m.compare(a, b, delta, drops, words, texture, texture)
    p = m.compare(a, b, delta[:, r], drops[:, r], words, texture[:, r], texture[:, r])
    torch.testing.assert_close(p[:3], (out[:, :, r], stats, ids))
    torch.testing.assert_close(out[:, 2], out[:, 3]+out[:, 4])
    torch.testing.assert_close(out[:, 4], out[:, 5]-out[:, 6])
    assert out[:, 4].sum(1).abs().max()<1e-10 and err.max()<1e-10


def test_votes_and_constant_detail():
    score = torch.tensor([[2., 3., 2.], [1., 1., 3.]])
    choices = torch.tensor([[0, 2], [2, 0], [2, 1]])
    x = m.votes(score, score, choices)
    assert x[-1].tolist()==[[.5, .5, 0.], [0., 1., 1.]]
    assert not m.detail(torch.ones(3, 3, 224, 224)).any()
