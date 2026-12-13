import numpy as np

from tf_sbir.erasure_envelope import intervals


def brute(a, b, labels, k):
    # Enumerate every pair's exchange point. No positive-envelope simplification.
    edges = {0., 1.}
    for i in range(len(a)):
        for j in range(i):
            l, r = a[i] - a[j], b[i] - b[j]
            if l * r < 0:
                edges.add(l / (l - r))
    points = np.array(sorted(edges))
    mid = (points[:-1] + points[1:])[:, None] * .5
    scores = a[None] + mid * (b - a)[None]
    counts = (scores[:, ~labels] > scores[:, labels].max(1, keepdims=True)).sum(1)
    hit = counts < k
    return [counts.min(), points[:-1][hit][0] if hit.any() else 1., np.diff(points)[hit].sum(),
            np.count_nonzero(hit & np.r_[True, ~hit[:-1]])]


def test_matches_brute_crossings():
    rng = np.random.default_rng(42)
    for _ in range(36):
        values = rng.standard_normal((2, 17))
        labels = np.array([True] * 5 + [False] * 12)
        for k in (1, 3, 10):
            expected = brute(*values, labels, k)
            result = intervals(*values, labels, k)
            np.testing.assert_allclose(result[2:6], expected, atol=1e-10, rtol=0)


def test_repeated_negatives_keep_multiplicity():
    a = np.array([.1, .9, .9, .9, .2])
    b = np.array([.5, .1, .1, .1, .6])
    labels = np.array([True, False, False, False, True])
    result = intervals(a, b, labels, 3)
    assert result[0] == 3 and result[1] == 0
    np.testing.assert_allclose(result[3:5], [7/12, 5/12])


def test_success_inside_only_and_success_at_both_ends():
    y = np.array([True, False, False])
    a, b = np.array([.6, 1., 0.]), np.array([.6, 0., 1.])
    np.testing.assert_allclose(intervals(a, b, y, 1)[2:6], [0, .4, .2, 1])
    z = np.array([False, True, True])
    np.testing.assert_allclose(intervals(a, b, z, 1)[2:6], [0, 0, .8, 2])
