import itertools

import torch

from tf_sbir import residual_word_evidence as r


def test_exhaustive_expected_and_maximum_relabelling():
    p = torch.tensor([[.3, .6, .08, .02]], dtype=torch.double)
    y = torch.tensor([[.9, .06, .01, .03]], dtype=torch.double)
    i, o, py, v = r.terms(p, y)
    assert i.item() == 0
    a, b = [x[0, 1:]/x[0, 1:].sum() for x in (p, y)]
    hypotheses = torch.stack([(a*b[list(z)]).sqrt().sum() for z in itertools.permutations(range(3))])
    torch.testing.assert_close(v[0, 0], hypotheses[0])
    torch.testing.assert_close(v[0, 1], hypotheses.mean())
    torch.testing.assert_close(v[0, 2], hypotheses[0]-hypotheses.mean())
    torch.testing.assert_close(v[0, 3], hypotheses.max())
    torch.testing.assert_close(v[0, 4], (p*y).sqrt().sum())
    torch.testing.assert_close(py.sigmoid(), y[:, 0])
    torch.testing.assert_close(o.sigmoid(), (p*y)[:, 0]/(p*y).sum(1))
    torch.testing.assert_close(r.terms(y, p)[-1][..., :-1], v[..., :-1])


def test_hidden_mass_survives_unit_roundoff():
    p = torch.tensor([[1., 1e-29, 2e-29]])
    y = torch.tensor([[1., 2e-23, 1e-23]])
    _, o, py, v = r.terms(p, y)
    assert torch.isfinite(o).all() and torch.isfinite(py).all()
    assert abs(float(v[0, 0])-2*2**.5/3)<1e-7
    assert abs(float(v[0, 3])-1)<1e-12


def test_brackets_duplicates_interpolation_and_exclusion():
    x = torch.tensor([[1., 2., 4., 2.]])
    y = torch.tensor([[1., 1., 3., 2.]])
    same = torch.ones(1, 4, 4, dtype=torch.bool)
    same[:, :, -1] = False
    same[:, -1, :] = False
    outcome = torch.tensor([[[0.], [4.], [6.], [80.]]])
    keep, gap, span = r.bracket(x, y, torch.ones(1, 4, 1), outcome, same)
    assert keep.tolist()==[[True, True, False, False]]
    assert span.tolist()==[[0., 2., 0., 0.]]
    assert gap[keep].flatten().tolist()==[-1., -3.]


def test_audit_keeps_repeated_gallery_rows_and_queries_separate():
    s = torch.tensor([[.5, .4, .7, .2, .4, .1], [.4, .6, .9, .3, .2, .7]])
    p = torch.tensor([[.9, .1], [.95, .05]])
    y = torch.tensor([[.7, .3]]).repeat(6, 1)
    labels, gl, src = torch.tensor([1, 0]), torch.tensor([1, 1, 0, 0, 0, 0]), torch.tensor([0, 5])
    a = r.audit(s, p, y, labels, gl, src, 2)
    assert tuple(a.shape)==(2, len(r.STRATA), 2+len(r.FIELDS))
    assert a[:, 4, 0].tolist()==[1., 3.]
    assert a[:, 2, 0].tolist()==[2., 2.]
    assert a[:, :, 2:].abs().max()<1e-12
    torch.testing.assert_close(a[:1], r.audit(s[:1], p[:1], y, labels[:1], gl, src[:1], 2))
