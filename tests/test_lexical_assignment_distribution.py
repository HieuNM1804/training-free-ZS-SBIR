from itertools import combinations_with_replacement, permutations

import numpy as np
from tf_sbir.lexical_assignment_distribution import all_eligible, probabilities


def test_all_nested_matrices_to_order_six():
    for n in range(1, 7):
        candidates = np.array(list(permutations(range(n))))
        for counts in combinations_with_replacement(range(n+1), n):
            c = np.asarray(counts)
            hits = (candidates < c[None]).sum(1)
            expected = np.bincount(hits, minlength=n+1) / len(hits)
            np.testing.assert_allclose(all_eligible(c), expected[n], rtol=0, atol=1e-12)
            for k in (1, n // 2 + 1, n+1):
                np.testing.assert_allclose(probabilities(c, k), expected[:k], rtol=0, atol=1e-12)


def test_large_matrix_moments():
    rng = np.random.default_rng(42)
    for n in (100, 1000):
        c = np.sort(rng.integers(n+1, size=n))
        vals = probabilities(c, n+1)
        index = np.arange(n+1)
        mean = c.mean()
        pairs = (c.sum()**2 - c @ c - 2 * (c @ np.arange(n-1, -1, -1))) / (n*(n-1))
        assert vals.min() >= 0
        np.testing.assert_allclose(vals.sum(), 1., atol=1e-12)
        np.testing.assert_allclose(index @ vals, mean, atol=1e-9)
        np.testing.assert_allclose((index * (index - 1)) @ vals, pairs, atol=1e-8)
        np.testing.assert_allclose(probabilities(c, 100), vals[:100], atol=1e-14)
