import torch
from torch.nn import functional as F

from tf_sbir import word_switch_spatial as m


def test_nested_orthogonality():
    rng = torch.Generator().manual_seed(42)
    x, y = F.normalize(torch.randn(2, 3, 11, generator=rng, dtype=torch.double), dim=-1)
    d = torch.randn(3, 9, 11, generator=rng, dtype=torch.double)
    du = torch.cat((d, (y-x-d.sum(1))[:, None]), 1)
    words = F.normalize(torch.randn(6, 11, generator=rng, dtype=torch.double))
    maps, _, _, errors, *_ = m.contrast(x, y, du, words)
    assert errors.max()<1e-10
    torch.testing.assert_close(maps[:, 0], maps[:, 1]+maps[:, 2])
    torch.testing.assert_close(maps[:, 2], maps[:, 3]+maps[:, 4])
    torch.testing.assert_close(maps[:, 4], maps[:, 5]+maps[:, 6])
    torch.testing.assert_close(maps[:, 7], (maps[:, 0]+maps[:, 8])/2)
    assert ((maps[:, 3]*maps[:, 4]).sum(-1)).abs().max()<1e-9
    # A patch-by-patch permutation should carry through both subspaces exactly.
    perm = torch.randperm(du.shape[1], generator=rng)
    changed = m.contrast(x, y, du[:, perm], words)
    torch.testing.assert_close(maps[:, :, perm], changed[0])


def test_assignment_excludes_every_redraw_of_the_same_source():
    src = torch.tensor([5, 3, 5, 4, 3, 1, 3])
    rng = torch.Generator().manual_seed(9)
    x = torch.randn(len(src), 6, generator=rng, dtype=torch.double)
    z = torch.randn(7, 6, generator=rng, dtype=torch.double)[src]
    ids = torch.stack((src, src+1), 1)
    stats = m.match(x, z, src, ids)
    for i, s in enumerate(src):
        j = torch.where(src!=s)[0]
        gaps = ((x[i]-x[j])*(z[i]-z[j])).sum(1)/2
        torch.testing.assert_close(stats[i, 2], gaps.mean())
        torch.testing.assert_close(stats[i, 3], (.5+.5*gaps.sign()).mean())
        assert stats[i, 4]==1. and stats[i, 5]==len(j)
