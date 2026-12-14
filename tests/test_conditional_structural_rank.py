import math

import torch
from torch.nn import functional as F

from tf_sbir.conditional_structural_rank import condition, multipliers, reference_sizes
from tf_sbir.structural_rank_evidence import log_evidence


def test_rank_probability_from_beta_integral():
    sizes = torch.tensor([1., 1.01, 4., 12.5, 17.], dtype=torch.double)
    n = 17
    h = multipliers(n, sizes)
    torch.testing.assert_close(h.mean(0), torch.ones_like(sizes))
    assert (h[1:] <= h[:-1]+1e-12).all()
    torch.testing.assert_close(h[:, 0], torch.ones(n+1, dtype=h.dtype))
    torch.testing.assert_close(h[:, -1].log(), log_evidence(n, n))
    for r in range(n+1):
        for i, m in enumerate(sizes.tolist()):
            p = math.comb(n, r)*m*math.exp(math.lgamma(m+n-r)+math.lgamma(r+1)-math.lgamma(m+n+1))
            assert abs(1+((n+1)*p-1)/m - h[r, i]) < 1e-11


def test_latent_event_independence_with_repeated_candidates_and_lexical_permutation():
    g = torch.Generator().manual_seed(42)
    q, y = [torch.randn(n, 9, generator=g).softmax(1) for n in (13, 20)]
    r = torch.randint(18, (len(q), len(y)), generator=g)
    u, t = [F.normalize(torch.randn(n, 7, generator=g)) for n in (17, 9)]
    sizes = reference_sizes(u, t)
    assert abs(float(sizes.sum()) - 26) < 1e-5
    h = multipliers(len(u), sizes).float()
    value = condition(q, y, r, h)
    brute = torch.stack([sum(q[i, k]*y[:, k]*h[r[i], k] for k in range(len(t))) for i in range(len(q))])
    torch.testing.assert_close(value, brute)
    ids = [2, 1, 7, 7]
    torch.testing.assert_close(condition(q[:2], y[ids], r[:2, ids], h), value[:2, ids])
    torch.testing.assert_close(condition(q.roll(1, 1), y.roll(1, 1), r, h.roll(1, 1)), value)
    equal = multipliers(len(u), sizes.mean().expand(len(t))).float()
    torch.testing.assert_close(condition(q, y, r, equal), (q @ y.T)*equal[r, 0])
