import torch

from tf_sbir import conditional_name_margin as m


def test_context_can_correct_a_small_gap_and_leave_another_intact():
    b = torch.tensor([[1., 1.1, 1.9, .99, .5, -1., 1.]], dtype=torch.double)
    e = torch.tensor([[.1, -.1, .1, .3, .7, -.3, .1]], dtype=torch.double)
    x, err = m.margins(b, e, b*(1+e), e, b, b, torch.tensor([0]))
    d = {k:x[0, :, i] for i, k in enumerate(m.FIELDS)}
    assert err < 1e-12
    assert d["rescued"].tolist()==[0, 1, 0, 0, 0, 0, 0]
    assert d["lost"].tolist()==[0, 0, 0, 1, 0, 0, 0]
    assert d["adverse"][4] and d["same_adjust"][5]==.5
    assert d["base"][-1]==.5 and d["updated"][-1]==.5
    torch.testing.assert_close(d["updated"]-d["base"], d["rescued"]-d["lost"])


def test_masks_leave_physical_copies_in_place():
    s = torch.tensor([[.25, .25, .4, .1, .9], [.4, .4, .3, .1, .8]])
    e = s.double()*.1
    a, err = m.audit(s, e, s*(1+e), s, s, s, torch.tensor([0, 2]),
                     torch.tensor([3, 0, 5, 2, 1]), torch.tensor([0, 0]), torch.tensor([0, 0, 0, 0, 1]), 2)
    assert err<1e-12
    assert a[:, :, 0].tolist()==[[3., 7., 2.], [3., 5., 2.]]
    assert a[0, 0, 1+m.FIELDS.index("base")]==.5
    assert a[0, 2, 1+m.FIELDS.index("base")]==.25
