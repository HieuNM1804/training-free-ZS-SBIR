import torch
from torch.nn import functional as F

from tf_sbir import conditional_name_residual as m


def setup():
    torch.manual_seed(42)
    frame = m.planes(*[F.normalize(torch.randn(9, 6)) for _ in range(2)])
    return frame, m.shuffled_frame(frame)


def explicit(p, y, frame, wrong, alt=None):
    def rooted(v):
        x = v.double().expand(len(v), -1).clone()
        x.fill_diagonal_(0.)
        return F.normalize(x.sqrt(), eps=1e-100)
    x, z = rooted(p), rooted(y if alt is None else alt)
    raw = (x*z).sum(1)
    no_mean = raw-x.sum(1)*z.sum(1)/(len(p)-1)
    def project(f):
        return no_mean-((f@x[..., None])*(f@z[..., None])).sum((1, 2))
    pair = torch.stack((raw, no_mean, project(frame), project(wrong)))
    return pair@(p.double()/p.double().sum()*y.double()/y.double().sum())


def test_exact_conditional_expectation_including_pivots_and_points():
    f, wrong = setup()
    p = torch.rand(5, 9, dtype=torch.double)
    p[0, :] *= 1e-44
    p[0, 1] = 1.
    p[1] *= 1e-37
    p[1, 1] = 1.
    p[2] *= 1e-27
    p[2, 2] = 1.
    p[3] = 0.
    p[3, 1] = 1.
    A = m.codes(p, f, wrong)
    B = m.codes(p, f, wrong, p.roll(2, 1))
    assert torch.allclose(wrong@wrong.transpose(1, 2), f@f.transpose(1, 2))
    assert wrong.diagonal(dim1=0, dim2=2).abs().max()==0
    assert wrong.sum(2).abs().max()<1e-10
    for y, alt in [(A, p), (B, p.roll(2, 1))]:
        outputs = torch.stack(m.agreements(A, y))
        for i, a in enumerate(p):
            for j, b in enumerate(p):
                expected = explicit(a, b, f, wrong, alt[j])
                torch.testing.assert_close(outputs[:, i, j], expected, rtol=1e-9, atol=1e-12)


def test_scores_do_not_depend_on_other_queries_or_gallery_rows():
    f, wrong = setup()
    p, y = torch.rand(3, 9), torch.rand(6, 9)
    y[4] = y[2]
    def scores(p, y):
        return m.scores(m.codes(p, f, wrong), m.codes(y, f, wrong),
                        m.codes(y, f, wrong, y.roll(4, 1)), p@y.T)
    s = scores(p, y)
    small = scores(p[:1], y[2:3])
    for k, value in s.items():
        torch.testing.assert_close(value[:, 2], value[:, 4])
        torch.testing.assert_close(value[:1, 2:3], small[k])
    torch.testing.assert_close(s["outside"]+s["reverse"], 2*s["original"])
    torch.testing.assert_close(s["outside"], scores(y, p)["outside"].T)
    assert not torch.allclose(s["outside"], s["wrong_names"])
