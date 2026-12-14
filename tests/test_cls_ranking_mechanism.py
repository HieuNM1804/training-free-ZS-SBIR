"""Scalar enumeration independent of batched pair gathering and group reductions."""

import itertools

import numpy as np
import pytest
import torch

from tf_sbir.cls_ranking_mechanism import analyze


def evaluate(a, b):
    return (float(a > b) + .5 * float(a == b))


def rates(left, right):
    x, y = evaluate(left, 0), evaluate(right, 0)
    same = x * (1-y) + (1-x) * y
    margin, bias = (left+right)/2, (left-right)/2
    return np.array([evaluate(left+right, 0), x*y, same, (1-x)*(1-y), x,
                     same*evaluate(left+right, 0), margin, abs(bias), margin**2, bias**2])


def transitions(a, b):
    first, second = rates(*a), rates(*b)
    u, v, w, z = first[:4]
    r, s, t, _ = second[:4]
    m, d = sum(a), a[0]-a[1]
    n, e = sum(b), b[0]-b[1]
    return np.array([v, evaluate(n, d)*evaluate(n, -d), evaluate(m, e)*evaluate(m, -e),
                     s, s*(1-v), v*(1-s), s*w, s*z, s*w*u, s*w*(1-u), v*t,
                     r*(1-u), u*(1-r), v*t*r])


@pytest.mark.parametrize("batch", [1, 3, 17])
def test_pairs_with_redraws_and_ties(batch):
    src = torch.tensor([4, 4, 1, 7, 2, 8, 2])
    group = torch.tensor([1, 1, 1, 1, 0, 0, 0])
    rng = np.random.default_rng(42)
    n = len(src)
    values = {k: rng.integers(-2, 3, size=(n, 9)).astype(float) for k in ("a", "b")}
    values["a"][0] = 0
    values["a"][1, 4] = values["a"][1, 7]
    # q times g.T gives the intended score table, including unused photo IDs.
    features = {k: (torch.as_tensor(x), torch.eye(9)) for k, x in values.items()}
    out, counts = analyze(features, src, group, [("a", "b")], batch=batch)
    assert set(out) == {"a", "b", "a__b"}
    for i, axis in itertools.product(range(n), range(2)):
        selected = [j for j in range(n) if src[j] != src[i] and int(group[j] != group[i]) == axis]
        assert counts[i, axis] == len(selected)
        rows = {key: [] for key in out}
        for j in selected:
            def margins(score):
                return (score[i, src[i]] - score[i, src[j]],
                        score[j, src[j]] - score[j, src[i]])
            a, b = margins(values["a"]), margins(values["b"])
            rows["a"].append(rates(*a))
            rows["b"].append(rates(*b))
            rows["a__b"].append(transitions(a, b))
        for key, expected in rows.items():
            np.testing.assert_allclose(out[key][i, axis], np.mean(expected, axis=0), atol=1e-12)
