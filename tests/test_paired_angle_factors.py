"""Compare the angular decomposition with explicit unit vectors and score ties."""

import itertools

import pytest
import torch
from torch.nn import functional as F

from tf_sbir.paired_angle_factors import analyze, events, factors, rotate


def test_counterfactual_is_realized_by_unit_sketch_vectors():
    rng = torch.Generator().manual_seed(42)
    q, r, x, y, g, h = [F.normalize(torch.randn(200, 11, generator=rng, dtype=torch.float64))
                       for _ in range(6)]
    u, v = F.normalize(q+r), F.normalize(q-r)
    s, c = (x-y).norm(dim=-1)/2, (x+y).norm(dim=-1)/2
    new_q, new_r = c[:, None]*u+s[:, None]*v, c[:, None]*u-s[:, None]*v
    dot = lambda a, b: (a*b).sum(-1)
    torch.testing.assert_close(dot(new_q, new_r), dot(x, y))
    torch.testing.assert_close(dot(new_q, new_q), torch.ones_like(s))
    direction = factors(dot(q, r), dot(q, g-h), dot(r, h-g))
    next_angle = factors(dot(x, y), dot(x, g-h), dot(y, h-g))
    assert direction[-1].all() and next_angle[-1].all()
    actual = rotate(next_angle, direction)
    expected = events(dot(new_q, g-h), dot(new_r, h-g))
    for t, ref in zip(actual, expected, strict=True):
        torch.testing.assert_close(t, ref, atol=0, rtol=0)
    # Scaling the photo difference by any positive scalar cannot change the outcome.
    scaled = factors(dot(q, r), 17*dot(q, g-h), 17*dot(r, h-g))
    for t, ref in zip(rotate(next_angle, scaled), expected, strict=True):
        torch.testing.assert_close(t, ref, atol=0, rtol=0)


@pytest.mark.parametrize("batch", (1, 4, 12))
def test_ties_and_undefined_axes_are_accounted_for(batch):
    group = torch.tensor([0, 0, 0, 1, 1, 1])
    src = torch.tensor([0, 1, 2, 4, 5, 6])
    q = torch.eye(7)[:6]
    q[0] = q[1]
    q[5] = -q[4]
    p = torch.eye(7)
    p[1] = p[2]
    out = analyze({"a": (q, p), "b": (torch.eye(7)[:6], p)}, src, group, [("a", "b")], batch)
    for i, axis in itertools.product(range(len(q)), range(2)):
        ids = [j for j in range(len(q)) if i != j and int(group[i] != group[j]) == axis]
        assert out["a"][i, axis, 0] == len(ids)
        bad = sum(int(abs(q[i] @ q[j]) == 1) for j in ids)
        assert out["a__b"][i, axis, 0] == len(ids)-bad
        assert out["a"][i, axis, -1] == bad/len(ids)
        triple = [events(q[i] @ (p[src[i]]-p[src[j]]), q[j] @ (p[src[j]]-p[src[i]])) for j in ids]
        torch.testing.assert_close(out["a"][i, axis, 1:4], torch.tensor(triple).double().mean(0))
    assert torch.isfinite(out["a__b"]).all()
