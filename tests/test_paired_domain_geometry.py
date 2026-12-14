import torch
from torch.nn import functional as F

from tf_sbir.paired_domain_geometry import analyze, COLUMNS, residual_readout, split_margins, win


def test_common_shift_invariant_and_unequal_redraw_counts():
    torch.manual_seed(42)
    q = F.normalize(torch.randn(9, 8, dtype=torch.double))
    g = F.normalize(torch.randn(5, 8, dtype=torch.double))
    src = torch.tensor([0, 0, 1, 1, 1, 2, 3, 3, 4])
    cat = torch.tensor([0, 0, 0, 1, 1])[src]
    score = q @ g[src].T
    delta = (q - g[src]).mean(0)
    offset = g[src] @ delta
    val, sizes = analyze(score, src, cat, offset, 3)
    shifted, _ = analyze(score-offset[None], src, cat, torch.zeros_like(offset), 7)
    col = COLUMNS.index
    for k in ("contrast", "contrast_win"):
        torch.testing.assert_close(val[..., col(k)], shifted[..., col(k)])
    for a, b in (("shifted_one_way", "one_way"), ("shifted_both", "own_both"),
                 ("shifted_same_choice", "same_choice"), ("remaining_sq", "preference_sq")):
        torch.testing.assert_close(val[..., col(a)], shifted[..., col(b)])
    total = sum(val[..., col(k)] for k in ("own_both", "same_choice", "reverse_both"))
    torch.testing.assert_close(total, torch.ones_like(total))
    for i in range(len(src)):
        for part in (0, 1):
            cols = torch.where((src != src[i]) & ((cat != cat[i]) == bool(part)))[0]
            assert sizes[i, part] == len(cols)
            left = score[i, i] - score[i, cols]
            right = score[cols, cols] - score[cols, i]
            m, d = split_margins(left, right)
            diff = g[src[i]] - g[src[cols]]
            torch.testing.assert_close(m, .5 * ((q[i] - q[cols]) * diff).sum(1))
            torch.testing.assert_close(d, .5 * (((q[i]-g[src[i]]) + (q[cols]-g[src[cols]])) * diff).sum(1))
            torch.testing.assert_close(val[i, part, col("one_way")], win(left).double().mean())
            torch.testing.assert_close(val[i, part, col("contrast")], m.mean())
            torch.testing.assert_close(val[i, part, col("preference_sq")], d.square().mean())


def test_tie_conventions_and_additive_affine_lens():
    cat = torch.tensor([0, 0, 1, 1])
    val, _ = analyze(torch.ones(4, 4), torch.arange(4), cat, torch.zeros(4))
    for key, expected in (("own_both", .25), ("same_choice", .5), ("reverse_both", .25), ("one_way", .5)):
        assert torch.all(val[..., COLUMNS.index(key)] == expected)
    gen = torch.Generator().manual_seed(42)
    args = dict(generator=gen, dtype=torch.double)
    states = torch.randn(9, 25, 13, **args).cumsum(1)
    g, b, proj = torch.randn(13, **args), torch.randn(13, **args), torch.randn(13, 8, **args)
    parts = residual_readout(states, g, b, proj, 1e-5)
    target = F.normalize(F.layer_norm(states[:, -1], (13,), g, b) @ proj)
    torch.testing.assert_close(parts.sum(1), target, rtol=0, atol=1e-12)
