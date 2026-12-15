import torch

from tf_sbir import spatial_condition_side as m


def test_exchange_keeps_the_joint():
    rng = torch.Generator().manual_seed(42)
    q, y = [torch.randn(n, 9, generator=rng).softmax(1) for n in (3, 4)]
    p = torch.rand(4, 3, 9, generator=rng)
    g = torch.randn(3, 4, generator=rng)
    scores, err, mins = m.scores(q, y, g, 2*p, torch.arange(9))
    assert err.max()<1e-6 and mins.min()>0
    torch.testing.assert_close(scores["sketch"], scores["shuffled"])
    for i in range(len(q)):
        for j in range(len(y)):
            joint = q[i]@(p[j, i]*y[j])
            for k, marginal in (("sketch", q[i]), ("photo", y[j])):
                torch.testing.assert_close(scores[k][i, j], g[i, j]*joint/(p[j, i]@marginal))


def test_sharp_law_and_zero_evidence():
    q = torch.tensor([[1., 0.], [.5, .5]], dtype=torch.double)
    y = q.flip(0)
    c = torch.tensor([[.2, .8], [.2, .8]], dtype=torch.double)
    fields = m.measure(q, y, c, torch.ones(2))
    assert fields[0, 1]==fields[0, 4]==fields[0, 6]==0
    assert fields[1, 6]>.29 and fields[1, 5]>.29
    neutral = m.measure(q, y, c*0+.5, torch.zeros(2))
    assert neutral[:, 3:7].abs().max()==0


def test_bounds_for_partial_spatial_projection():
    rng = torch.Generator().manual_seed(42)
    q, y = torch.randn(2, 100, 9, generator=rng).softmax(-1)
    radius = torch.rand(100, generator=rng)
    c = .5+((2*torch.rand(100, 9, generator=rng)-1)*radius[:, None]).asin()/torch.pi
    out = m.measure(q, y, c, radius)
    assert (out[:, 5]<=out[:, 4]+1e-6).all()
