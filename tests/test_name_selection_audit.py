import torch

from tf_sbir import name_selection_audit as study


def test_donor_masks_match_direct_fractional_ties_and_every_exclusion():
    torch.manual_seed(42)
    for n in (4, 10):
        s = torch.randint(0, 3, (n*2, n)).float()
        source = torch.arange(n*2)%n
        values = torch.rand_like(s).double()
        for k in range(1, n):
            expected = []
            for src, val in zip(source, values, strict=True):
                used = torch.arange(n)!=src
                score = s[:, used]
                cut = score.topk(k, dim=1).values[:, -1:]
                greater, same = score>cut, score==cut
                fraction = (k-greater.sum(1, keepdim=True)).double()/same.sum(1, keepdim=True)
                expected.append(((greater+same*fraction)@val[used])/k)
            result = study.selected(values, source, study.donors(s, source, k), k)
            torch.testing.assert_close(result, torch.stack(expected), atol=1e-12, rtol=1e-10)


def test_tied_duplicate_opponents_and_no_redraw():
    s = torch.tensor([[2., 1., 1., 2.], [2., 2., 2., 2.], [0., 1., 1., 2.]])
    source = torch.tensor([0, 0, 1])
    n, z = study.evaluate(s, (s, -s), source, 2)
    assert n.tolist()==[[1, 1], [1, 1], [2, 0]]
    assert z[2, 2].tolist()==[0., 0.]
    assert z[0, 3, 0]==.75
    assert z[2, 3, 0]==.25
    torch.testing.assert_close(z[:2, :, 0]+z[:2, :, 1], torch.ones_like(z[:2, :, 0]))
