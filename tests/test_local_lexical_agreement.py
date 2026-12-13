import torch
from torch.nn import functional as F

from tf_sbir.local_agreement_retrieval import local_agreement
from tf_sbir.local_lexical_agreement import local


def inputs():
    generator = torch.Generator().manual_seed(42)
    def sample(*shape):
        return torch.randn(*shape, generator=generator, dtype=torch.float64)
    u = F.normalize(sample(5, 64))
    v = F.normalize(u + .02 * sample(5, 64))
    p = sample(5, 31).softmax(1)
    delta = .002 * sample(5, 9, 64)
    raw = sample(5, 9, 64)
    words = F.normalize(sample(31, 64))
    return u, v, p, delta, raw, words


def direct(u, v, p, delta, raw, words):
    size = delta.norm(dim=2)
    mass = F.normalize(size, p=1, dim=1)
    total = size.sum(1, keepdim=True)
    return local_agreement(u, v, p, mass, total, raw, words)


def test_geometric_agreement_matches_locked_formula():
    x = inputs()
    y, err = local(*x)
    p = direct(*x)
    torch.testing.assert_close(p, y["agree_first_before"], rtol=1e-9, atol=1e-12)
    assert err < 1e-6
    torch.testing.assert_close(p.sum(1), torch.ones_like(p[:, 0]))
    # The original profile and word order controls preserve their chosen marginals.
    torch.testing.assert_close(y["condition_order"].sort(1).values, y["move_inside"].sort(1).values)
    torch.testing.assert_close(y["condition_profile"].sort(1).values, y["agree_first"].sort(1).values)


def test_query_independence_permutation_and_duplicates():
    *rows, words = inputs()
    expected = direct(*rows, words)
    for indices in ([2], [1, 2, 2, 4], [4, 2, 0]):
        result = direct(*(x[indices] for x in rows), words)
        torch.testing.assert_close(result, expected[indices])
    u, v, p, delta, raw = rows
    torch.testing.assert_close(direct(u, v, p, delta.flip(1), raw.flip(1), words), expected)


def test_repeated_patch_locations_preserve_prior_conditioning():
    u, v, p, delta, raw, words = inputs()
    raw = raw[:, :1, :].expand_as(raw)
    result = direct(u, v, p, delta, raw, words)
    expected = (.5 * (100 * (v @ words.T) + p.log())).softmax(1)
    torch.testing.assert_close(result, expected)
    duplicated = direct(u, v, p, delta.repeat_interleave(2, 1) / 2, raw.repeat_interleave(2, 1), words)
    torch.testing.assert_close(duplicated, result)
