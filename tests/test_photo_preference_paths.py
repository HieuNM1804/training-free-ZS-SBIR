import pytest
import torch
from torch.nn import functional as F

from tf_sbir import photo_preference_paths as m


def test_two_writes():
    rng = torch.Generator().manual_seed(51)
    c, d = torch.randn(2, 6, 7, generator=rng)
    p, w = torch.randn(7, 5, generator=rng), torch.randn(13, 5, generator=rng)
    f = lambda x: x.sin()
    read = lambda x: x@p
    z = m.readouts(c, c+d, c+f(c), c+d+f(c+d), read, w)
    for j, k in enumerate(m.CORNERS):
        h = c+int(k[0])*d+f(c+int(k[1])*d)
        torch.testing.assert_close(z[:, j], 100*(F.normalize(read(h))@w.T), atol=1e-4, rtol=1e-5)


def test_order_and_mass_separation():
    rows = torch.rand((6, 4, 13), generator=torch.Generator().manual_seed(8)).double()
    rows[0, 1, 3:8] = .3
    with pytest.raises(ValueError):
        m.distributions(rows[:, :3])
    p = rows.softmax(2)
    views = m.distributions(p)
    assert tuple(views)==m.KEYS and len(views)==12
    for name, y in views.items():
        indices = views[name[:2]].argsort(dim=1, descending=True, stable=True)
        torch.testing.assert_close(y.gather(1, indices), views[name[-2:]].sort(1, descending=True).values)
    # A permutation-invariant response can only receive the mass contribution.
    a = {k: x.sqrt().sum(1) for k, x in views.items()}
    order1, mass1, order2, mass2 = m.components(a)
    assert max(order1.abs().max(), order2.abs().max())<1e-12
    torch.testing.assert_close(mass1+mass2, a["11"]-a["00"])
    raw = {k: x[:, 2].log() for k, x in views.items()}
    z = m.components(raw)
    torch.testing.assert_close(sum(z), raw["11"]-raw["00"])
    torch.testing.assert_close(sum(z[:2]), ((raw["11"]-raw["01"])+(raw["10"]-raw["00"]))/2)


def test_other_drawings_do_not_change_the_scores():
    src = torch.tensor([0, 1, 1, 3, 4])
    eye = F.one_hot(src, 7).double()
    tables = {k: eye for k in m.KEYS}
    a = torch.arange(28, dtype=torch.double).view(7, 4)
    z, shift, count = m.preference(tables, src, a, eye, -eye, 1)
    assert count==18 and (z[:, 3:6]==torch.tensor([1., 0., 1.])).all()
    torch.testing.assert_close(shift, a[src].mean(0)-a.mean(0))
    torch.testing.assert_close(z[:, 6], shift[-1].expand(len(z)))
    torch.testing.assert_close(z[:, 7], z[:, 0])
    assert torch.equal(eye, F.one_hot(src, 7).double())
