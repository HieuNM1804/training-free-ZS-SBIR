import torch
from torch.nn import functional as F

from tf_sbir.structure_conditioned_agreement import maximal, conditional, explained


def test_maximal_equality_preserves_the_two_marginals_for_each_pair():
    rng = torch.Generator().manual_seed(42)
    p, q = [torch.randn(n, 7, dtype=torch.double, generator=rng).softmax(-1) for n in (3, 5)]
    q[2] = p[1]
    q[3] = q[4]
    diag = maximal(p, q, chunk=2)
    torch.testing.assert_close(diag, 1-.5*torch.cdist(p, q, p=1))
    indep = p @ q.T
    h = torch.rand_like(indep)
    score = conditional(indep, diag, h)
    for i, x in enumerate(p):
        for j, y in enumerate(q):
            equal = x.minimum(y)
            joint = equal.diag()
            if not torch.equal(x, y):
                joint = joint+torch.outer(x-equal, y-equal)/(1-equal.sum())
            mix = (1-h[i, j])*torch.outer(x, y)+h[i, j]*joint
            torch.testing.assert_close(mix.sum(1), x)
            torch.testing.assert_close(mix.sum(0), y)
            torch.testing.assert_close(mix.trace(), score[i, j])
    torch.testing.assert_close(diag[:, 3], diag[:, 4])
    assert ((score >= indep) & (score <= diag)).all()


def test_projection_has_the_claimed_residual_and_is_inductive():
    rng = torch.Generator().manual_seed(42)
    p, q = [F.normalize(torch.randn(n, 13, generator=rng)) for n in (4, 8)]
    q[0], q[1] = p[0], -p[0]
    a = explained(p, q)
    assert torch.isclose(a[0, 0], torch.tensor(1.)) and a[0, 1] == 0
    diff = p[:, None]-(p @ q.T).relu()[:, :, None]*q[None]
    torch.testing.assert_close(a, 1-diff.square().sum(-1))
    torch.testing.assert_close(a[1:2, 3:6], explained(p[1:2], q[3:6]))


def test_posterior_share_inverts_prior_mixing_and_caps_relative_growth():
    from tf_sbir.conditional_agreement_posterior import weighted

    w = torch.tensor([0., 1e-16, .02, .5, .001, .03, .7], dtype=torch.float64)
    m = torch.tensor([0., 1e-4, .2, .6, .1, .65, .7], dtype=torch.float64)
    k = torch.tensor([1., .1, .25, .6, 0., 1., .8], dtype=torch.float64)
    a = weighted(w, m, k)
    assert a[0] == 0 and a[1] < 2e-16
    assert (a >= w-1e-14).all() and (a <= conditional(w, m, k)+1e-14).all()
    r = k[1:]*a[1:]/m[1:]
    torch.testing.assert_close(conditional(w[1:], m[1:], r), a[1:], atol=1e-18, rtol=1e-10)
    torch.testing.assert_close((r*m[1:])/a[1:], k[1:])
    assert ((1-k)*a <= w+1e-14).all()
