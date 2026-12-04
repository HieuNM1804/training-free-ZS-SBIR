import numpy as np
import torch
from torch.nn.functional import normalize

from matched_scores import contrast, matched_null, matched_triplets, orthogonal_cosine


def test_equal_text_boundaries_and_unbracketed_positives():
    text = np.array([0., .16, .16, .3, .6, .6, .85, 1.])
    relevant = np.array([True, True, False, False, True, False, False, True])
    p, low, high = matched_triplets(text, relevant, np.arange(8))
    assert (p.tolist(), low.tolist(), high.tolist()) == ([4], [3], [6])
    wins, margins = contrast(np.stack([text, 2*text, relevant.astype(float)]), (p, low, high))
    np.testing.assert_allclose(wins, [.5, .5, 1.])
    np.testing.assert_allclose(margins, [0., 0., 1.], atol=1e-12)
    assert not len(matched_triplets(text, relevant, np.flatnonzero(relevant))[0])


def test_equal_energy_random_plane_and_direct_geometry():
    rng = torch.Generator().manual_seed(41)
    u = normalize(torch.randn(5, 31, dtype=torch.float64, generator=rng))
    basis = torch.linalg.qr(torch.randn(5, 31, 8, dtype=torch.float64, generator=rng)).Q
    other = matched_null(u, basis, torch.randperm(31, generator=rng), torch.ones(31, dtype=torch.float64))
    def perpendicular(x, b):
        return x - (x @ b) @ b.T
    z = normalize(torch.randn(23, 31, dtype=torch.float64, generator=rng))
    for i, b in enumerate(basis):
        r = perpendicular(u[i], b)
        torch.testing.assert_close(r.norm(), perpendicular(u[i], other[i]).norm())
        torch.testing.assert_close(other[i].T @ other[i], b.T @ b)
        torch.testing.assert_close(orthogonal_cosine(z, b, r), normalize(perpendicular(z, b)) @ (r/r.norm()))
