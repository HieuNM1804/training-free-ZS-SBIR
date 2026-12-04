"""Algebraic regressions with generated shapes and vectors, independent of CLIP and benchmark data."""
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.nn.functional import normalize

from shape_query import binding_queries, ink_anisotropy


def test_ink_sign_and_blank(tmp_path: Path):
    horizontal = np.full((41, 61), 255, dtype=np.uint8)
    horizontal[15:19, 8:48] = 0
    shifted = np.pad(horizontal, ((3, 5), (7, 2)), constant_values=255)
    values = []
    for index, array in enumerate((horizontal, horizontal.T, shifted, np.full_like(horizontal, 255))):
        path = tmp_path / f'{index}.png'
        Image.fromarray(array).save(path)
        values.append(ink_anisotropy(path))
    assert values[0] > 0
    np.testing.assert_allclose(values, [values[0], -values[0], values[0], 0], atol=1e-12)


def test_null_span_and_opposite_captions():
    rng = torch.Generator().manual_seed(42)
    def draw(*shape):
        return torch.randn(*shape, dtype=torch.float64, generator=rng)
    atoms = normalize(draw(12, 39), dim=-1)
    atoms[1] = atoms[0]
    ids = torch.stack((torch.arange(8), torch.arange(3, 11), torch.arange(4, 12)))
    weights = draw(3, 8).softmax(-1)
    cue = torch.tensor([0.0, 0.35, -0.76], dtype=torch.float64)
    descriptor, generic = draw(12, 39) / 10, draw(39) / 10
    variants, change, _, checks = binding_queries(atoms, ids, weights, cue, descriptor, generic)
    flipped, _, _, _ = binding_queries(atoms, ids, weights, -cue, descriptor, generic)
    assert max(checks.values()) < 1e-12
    torch.testing.assert_close(variants['bound'], flipped['reversed'])
    torch.testing.assert_close(variants['reversed'], flipped['bound'])
    torch.testing.assert_close(variants['bound'][0], variants['baseline'][0])
    assert change[1:].norm() > 0
    # Moving all adjective contrasts together must leave the noun interaction fixed.
    shared = draw(39)
    shifted, _, _, _ = binding_queries(atoms, ids, weights, cue, descriptor + shared, generic + shared)
    torch.testing.assert_close(shifted['bound'], variants['bound'])
