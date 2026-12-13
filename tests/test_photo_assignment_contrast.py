"""Compare both analytic single-arm interventions with exhaustive label-preserving draws."""

from itertools import permutations, product

import numpy as np
import pytest
import torch


def test_all_assignments_three_classes_signed_and_tied():
    pytest.importorskip("numba")
    from experiments.photo_error_coupling.exact import probabilities

    rng = np.random.default_rng(42)
    gl = torch.tensor([0, 1, 2, 1, 0, 2, 1])
    ql = gl.repeat(4)
    groups = [torch.where(gl == j)[0] for j in range(3)]
    sizes = np.array(list(map(len, groups)))
    g = torch.from_numpy(rng.integers(-2, 4, size=(len(ql), len(gl)))).double()
    w = torch.from_numpy(rng.integers(0, 4, size=g.shape)).double()
    g[:3] = -1
    w[:3] = w[:3].clamp_min(1)
    truth = ql[:, None] == gl[None]
    actual = g * w
    top = actual.masked_fill(~truth, -torch.inf).max(1).values
    neg_count, pos_count = [], []
    for draws in product(*(permutations(idx.tolist()) for idx in groups)):
        order = torch.empty_like(gl)
        for idx, draw in zip(groups, draws, strict=True):
            order[idx] = torch.tensor(draw)
        shuffled = g * w[:, order]
        shifted = shuffled.masked_fill(~truth, -torch.inf).max(1).values
        neg_count.append(((shuffled > top[:, None]) & ~truth).sum(1).numpy())
        pos_count.append(((actual > shifted[:, None]) & ~truth).sum(1).numpy())
    for k in range(1, 5):
        neg, pos, mean, best = probabilities(g, w, ql, gl, groups, sizes, k)
        np.testing.assert_allclose(neg, (np.array(neg_count) < k).mean(0), atol=1e-12, rtol=0)
        np.testing.assert_allclose(pos, (np.array(pos_count) < k).mean(0), atol=1e-12, rtol=0)
        np.testing.assert_allclose(mean, np.mean(neg_count, 0), atol=1e-12, rtol=0)
        np.testing.assert_array_equal(best, top.numpy())
