from itertools import combinations
from math import comb

import torch
import pytest

from tf_sbir.structural_rank_evidence import maximum_law, log_evidence, rank


def test_all_interleavings_up_to_eight_by_six():
    for n in range(1, 9):
        for m in range(1, 7):
            targets = [slots[0] for slots in combinations(range(n+m), m)]
            assert len(targets) == comb(n+m, m)
            table = torch.bincount(torch.tensor(targets), minlength=n+1).double()/len(targets)
            torch.testing.assert_close(maximum_law(n, m), table)
            score = (1-1/m)+(n+1)/m*table
            torch.testing.assert_close(log_evidence(n, m).exp(), score)
    with pytest.raises(ValueError):
        maximum_law(5, 0)


def test_symmetric_population_mixture_and_null_expectation():
    n = 4096
    pmf = maximum_law(n, n)
    score = log_evidence(n, n).exp()
    assert pmf[0] == .5 and pmf.min() >= 0
    assert torch.isclose(pmf.sum(), torch.tensor(1., dtype=pmf.dtype))
    assert (score[1:] <= score[:-1]).all() and score.min() >= 1-1/n
    assert abs(score[0]-(1.5-.5/n)) < 1e-12
    assert abs(score.mean()-1) < 1e-12
    torch.testing.assert_close(maximum_law(n, 1), torch.ones_like(pmf)/(n+1))


def test_no_access_to_other_candidates_or_other_queries_with_duplicates():
    q = torch.tensor([[1., 0.], [2., 1.], [0., 1.]])
    g = torch.tensor([[0., 1.], [1., 0.], [0., 1.], [2., 2.]])
    ref = torch.tensor([[0., 1.], [2., 1.], [0., 1.], [0., 0.]])
    expected = ((q @ ref.T)[:, None] >= (q @ g.T)[:, :, None]).sum(2)
    torch.testing.assert_close(rank(q, g, ref), expected)
    torch.testing.assert_close(rank(q[[2, 0]], g[[2, 2, 0]], ref.flip(0)), expected[[2, 0]][:, [2, 2, 0]])
    for i in range(len(q)):
        for j in range(len(g)):
            assert rank(q[i:i+1], g[j:j+1], ref)[0, 0] == expected[i, j]
