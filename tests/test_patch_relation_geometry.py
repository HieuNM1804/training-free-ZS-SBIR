import torch
from torch.nn import functional as F

from tf_sbir.patch_relation_geometry import PatchRelations, remove


def test_lag_nuisance_axis_and_site_nullspace():
    model = PatchRelations()
    assert model.site.shape == (1176, 49)
    assert model.partial.shape == model.scrambled.shape == (1176, 83)
    gen = torch.Generator().manual_seed(42)
    z = torch.randn(4, 1176, generator=gen, dtype=torch.double)
    grid = torch.arange(49)
    xy = torch.stack([grid//7, grid%7], 1)
    diff = xy[model.right] - xy[model.left]
    _, idx = torch.unique(diff, dim=0, return_inverse=True)
    row = torch.randn(4, 49, generator=gen, dtype=torch.double)
    lag = torch.randn(4, 84, generator=gen, dtype=torch.double)
    nuisance = row[:, model.left] + row[:, model.right] + lag[:, idx]
    clean = lambda x: remove(remove(x, model.site), model.partial)
    torch.testing.assert_close(clean(z+nuisance), clean(z), rtol=0, atol=1e-12)
    torch.testing.assert_close(clean(clean(z)), clean(z), rtol=0, atol=1e-12)
    torch.testing.assert_close(clean(z) @ nuisance.T, torch.zeros(4, 4, dtype=z.dtype), rtol=0, atol=1e-11)
    assert remove(remove(nuisance, model.site), model.scrambled).norm() > 1


def test_site_projection_equals_u_centering_and_images_are_independent():
    model = PatchRelations(4)
    gen = torch.Generator().manual_seed(27)
    x = torch.randn(3, 16, 12, generator=gen, dtype=torch.double)
    y = x - x.mean(2, keepdim=True)
    a = torch.cdist(y, y).square()
    n = len(a[0])
    uc = a - (a.sum(2, keepdim=True)+a.sum(1, keepdim=True))/(n-2) + a.sum((1, 2), keepdim=True)/((n-1)*(n-2))
    desc = model.descriptors(x)
    torch.testing.assert_close(desc["site"], F.normalize(uc[:, model.left, model.right]).float())
    alone = model.descriptors(x[1:2])
    for key in desc:
        torch.testing.assert_close(desc[key][1], alone[key][0])
    # Channel permutations commute with token centering, an arbitrary shared offset cancels.
    new = model.descriptors(x.roll(3, 2)+x[:, :1])
    for key in ("site", "joint", "distance", "cka"):
        torch.testing.assert_close(desc[key], new[key])
