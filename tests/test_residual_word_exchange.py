import torch
from torch.nn import functional as F

from tf_sbir import residual_word_exchange as x


def fixture():
    torch.manual_seed(42)
    p, y = [torch.rand(5, 12, dtype=torch.double) for _ in range(2)]
    for q in (p, y):
        q[:, 0] += 4.
    u, v = [F.normalize(torch.randn(12, 6, dtype=torch.double)) for _ in range(2)]
    return F.normalize(p, p=1), F.normalize(y, p=1), u, v


def test_axes_are_order_invariant_and_hit_no_removed_coordinate():
    _, _, u, v = fixture()
    a, b = x.planes(u, v), x.planes(v, u)
    torch.testing.assert_close(a.transpose(1, 2)@a, b.transpose(1, 2)@b)
    assert a.diagonal(dim1=0, dim2=2).abs().max()==0
    assert a.sum(2).abs().max()<1e-12


def test_exact_difference_dot_product_and_assignment_swap():
    p, y, u, v = fixture()
    f = x.planes(u, v)
    i, j = torch.tensor([0, 1]), torch.tensor([2, 3])
    s, w = torch.rand(5, 5).double(), torch.zeros(2, dtype=torch.long)
    table = x.block(p, y, s, f, i, j, w)
    gap = x.measures(table)[..., 0]
    a, b = (F.normalize(q[:, 1:].sqrt()) for q in (p, y))
    def direct(a, b):
        return ((a[i]-a[j])*(b[i]-b[j])).sum(1)/2
    torch.testing.assert_close(gap[:, 4], direct(a, b))
    z = f[0, :, 1:]
    projector = torch.eye(11, dtype=torch.double)-1/11-z.T@z
    torch.testing.assert_close(gap[:, 8], direct(a@projector, b@projector))
    torch.testing.assert_close(gap[:, 4], gap[:, 5]+gap[:, 7]+gap[:, 8])
    flipped = x.measures(table.flip(2))
    torch.testing.assert_close(flipped[..., 0], -gap)
    torch.testing.assert_close(flipped[..., 1:3], 1-x.measures(table)[..., 1:3])


def test_pair_support_distinct_sources_and_no_filtering_on_score():
    p, y, u, v = fixture()
    src = torch.tensor([0, 0, 1, 2, 3])
    y[1] = y[0]
    other = src!=0
    scores = torch.eye(5)
    counts, record = x.analyze(p, y, scores, src, other, x.planes(u, v))
    assert counts.tolist()==[18, 6]
    assert record[:, :, 0].tolist()==[[18, 18], [6, 6]]
    m = record[:, :, 1:].reshape(2, 2, len(x.FIELDS), len(x.METRICS))
    assert m[:, :, 0, 1].tolist()==record[:, :, 0].tolist()
    changed = y.clone()
    changed[2, 0], changed[2, 3] = 0., 1.
    _, again = x.analyze(p, changed, scores, src, other, x.planes(u, v))
    assert again[0, 0, 0]<18 and again[0, 1, 0]==18
