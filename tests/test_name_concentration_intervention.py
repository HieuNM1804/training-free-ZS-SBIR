import torch

from tf_sbir import name_concentration_intervention as method


def test_all_four_coordinates_and_batch_independence():
    torch.manual_seed(42)
    raw = torch.randn(7, 23).double()
    p = torch.randn_like(raw).softmax(1)
    arms = method.hybrids(raw, p)
    torch.testing.assert_close(arms[8:].sort(2).values, arms[:8].sort(2).values)
    torch.testing.assert_close(arms[:, :1], method.hybrids(raw[:1], p[:1]))
    ref = [method.split(z) for z in (raw, p.log())]
    for mask, arm in enumerate(arms):
        factors = method.split(arm.double().log())
        for j in range(3):
            torch.testing.assert_close(factors[j], ref[(mask>>j)&1][j], rtol=1e-5, atol=1e-6)
        order = p if mask&8 else raw
        torch.testing.assert_close(order.argsort(1), arm.argsort(1))


def test_rank_only_without_changing_concentration():
    z = torch.tensor([[2., 1., -2., 0., .5]])
    p = z.flip(1).softmax(1)
    arms = method.hybrids(z, p)
    for i in range(8):
        torch.testing.assert_close(arms[i], z.softmax(1))
        torch.testing.assert_close(arms[i+8], p)
