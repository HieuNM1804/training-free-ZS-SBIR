"""Ordinal factors are invariant to arbitrary increasing row transforms with ties preserved."""

import torch

from tf_sbir.ordinal_pair_geometry import midranks, summarize


def test_tied_rank_against_scalar_enumeration():
    x = torch.tensor([[1., 1., -1., 0., 4.], [3., 3., 3., 3., 3.], [-2., 4., 2., 2., 2.]])
    expected = torch.zeros_like(x, dtype=torch.float64)
    for i, row in enumerate(x):
        for j, value in enumerate(row):
            expected[i, j] = ((row < value).sum()-(row > value).sum())/2
    torch.testing.assert_close(midranks(x), expected, rtol=0, atol=0)


def test_pair_results_and_invariance_to_transforms():
    rng = torch.Generator().manual_seed(42)
    src = torch.tensor([2, 3, 0, 2, 5])
    subset = torch.tensor([True, False, True, True, False, True, True, True])
    scores = [torch.randn(5, 8, generator=rng, dtype=torch.float64) for _ in range(2)]
    def measured(transform):
        inputs = {k: (transform(x), None) for k, x in zip(("x", "y"), scores, strict=True)}
        return summarize(inputs, src, subset, [("x", "y")])
    original = measured(lambda x: x)
    affine = measured(lambda x: x*torch.arange(1, 6)[:, None]+3)
    nonlinear = measured(lambda x: x.exp())
    for key, values in original.items():
        assert values[0] == 18
        torch.testing.assert_close(affine[key], values)
        if key.startswith(("ranks__", "within_ranks__")):
            torch.testing.assert_close(nonlinear[key], values)
    for mode in ("ranks", "within_ranks"):
        for k in ("x", "y"):
            torch.testing.assert_close(original["scores__"+k][:5], original[mode+"__"+k][:5])
