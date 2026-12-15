from itertools import permutations

import torch
from torch.nn import functional as F

from tf_sbir import name_concentration_origin as m


def test_six_orders_and_exact_recovery_under_shifts_and_permutations():
    torch.manual_seed(42)
    a, b = [torch.randn(11, 12, dtype=torch.double) for _ in range(2)]
    diff, levels = m.study_pair(a, b)
    aa, bb = m.split(a), m.split(b)
    def evaluate(state):
        def value(g):
            scale, gap, rest = g
            z = torch.cat((gap, rest), 1)
            return F.normalize((z-z.mean(1, keepdim=True)), dim=1)*scale*z.shape[1]**.5
        z = value([aa[j] if j in state else bb[j] for j in range(3)])
        x = value([bb[j] if j in state else aa[j] for j in range(3)])
        d = (z.softmax(1).sqrt()-x.softmax(1).sqrt()).sum(1)/a.shape[1]**.5
        return torch.stack((d*.5, d.sign()*.25), 1)
    exact = torch.zeros_like(diff[:, :, 1:])
    for order in permutations(range(3)):
        subset = set()
        for j in order:
            start = evaluate(subset)
            subset.add(j)
            exact[:, :, j] += (evaluate(subset)-start)/6
    torch.testing.assert_close(diff[:, :, 1:], exact)
    torch.testing.assert_close(diff[:, 0, 0], levels[:, 0, 0]-levels[:, 1, 0])
    torch.testing.assert_close(diff, -m.study_pair(b+4., a.flip(1)-3.)[0])


def test_scale_only_and_identical_photos():
    x = torch.tensor([[2., .5, 0., 0., -2.]], dtype=torch.double)
    d, _ = m.study_pair(x, 2*x)
    assert d[0, 1, 1]==.5
    torch.testing.assert_close(d[:, :, 2:], torch.zeros_like(d[:, :, 2:]))
    src = torch.tensor([0, 0, 3, 3])
    out, mask = m.local(torch.rand(4, 5), src, x.repeat(5, 1), 3)
    assert mask.all()
    torch.testing.assert_close(out, torch.zeros_like(out))


def test_uniform_topk_sign_and_source_repeats():
    source = torch.tensor([1, 0, 0, 1])
    scores = torch.tensor([[.4, .2, .9, .8], [.2, .3, .2, .5], [.1, .2, .3, .4], [.2, .7, .5, .1]])
    logits = torch.tensor([[.1, .2, .3, .4], [.1, .1, .3, .7], [.1, .8, .9, .7], [.3, .2, .3, .1]])
    rows, _ = m.local(scores, source, logits, 2)
    root = logits.double().softmax(1).sqrt().mean(1)
    for i, src in enumerate(source):
        z = scores[i].clone()
        z[src] = -1.
        j = z.topk(2).indices
        torch.testing.assert_close(rows[i, -1, 1, 0], (root[src]-root[j]).sign().mean()/2)
