import pytest
import torch

from tf_sbir.reference_rank_spectrum import assign, profile, conditions


def test_conditioning_really_marginalizes_the_reference_index():
    rng = torch.Generator().manual_seed(42)
    draw, photo, bank = (torch.rand(n, 10, generator=rng, dtype=torch.double).softmax(-1)
                         for n in (4, 11, 7))
    bank[0] = bank[1]  # Every seen row contributes, even when two are identical.
    score = draw@assign(photo, profile(bank)).T
    direct = torch.stack([draw@assign(photo, p.sort(descending=True).values).T for p in bank]).mean(0)
    torch.testing.assert_close(score, direct)
    torch.testing.assert_close(profile(bank), profile(bank.flip(0)))


def test_preserves_order_and_independence():
    p = torch.tensor([[.2, .4, .4], [.2, .1, .7]])
    a = torch.tensor([[.8, .17, .03], [.2, .7, .1]])
    out = conditions(p, p.flip(1), a, a.square()/a.square().sum(1, keepdim=True))
    torch.testing.assert_close(out["reference"][0], torch.tensor([.065, .75, .185]))
    torch.testing.assert_close(out["own_before"], p)
    alone = conditions(p[1:], p[1:].flip(1), a, a.square()/a.square().sum(1, keepdim=True))
    for k, values in out.items():
        torch.testing.assert_close(values[1:], alone[k])
        torch.testing.assert_close(values.sum(1), torch.ones(len(p)))
    with pytest.raises(ValueError):
        profile(a[:-2])
    with pytest.raises(ValueError):
        profile(a*2)
    with pytest.raises(ValueError):
        assign(p, torch.tensor([1., 2., 3.]))
